//
// SPDX-FileCopyrightText: Copyright 2021-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the License); you may
// not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an AS IS BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

#include "ethos_u55_performance.hpp"

#include "common/common.hpp"

#include "architecture/architecture.hpp"
#include "compiler/shape_util.hpp"
#include "ethos_u55.hpp"

namespace regor
{

static const Point2i s_SubkernelLimits[size_t(EthosU55NpuOp::Last) + 1] = {
    {0, 0},  // No kernel
    {8, 8},  // Convolution
    {8, 8},  // Depthwise
    {1, 1},  // VectorProduct
    {8, 8},  // Pooling
    {8, 8},  // ReduceSum
    {1, 1},  // Elementwise
    {1, 1},  // Dma
    {0, 0},  // Compound
};

static constexpr bool OpUsesMacs(EthosU55NpuOp npuOp)
{
    return (npuOp >= EthosU55NpuOp::Convolution) && (npuOp <= EthosU55NpuOp::ReduceSum);
}

EthosU55Performance::EthosU55Performance(ArchEthosU55 *arch, const EthosU55PerfInfo *perfInfo) : _arch(arch)
{
    _perfInfo = perfInfo;
}

CycleCost EthosU55Performance::MeasureCycleCost(const PerformanceQuery &query)
{
    CycleCost cycles;
    EthosU55Cycles cycleComponents = {};
    auto npuOp = _arch->GetHWOp(query.type);
    const bool recordToDb = _db && _nextId != -1;

    // Convolution/Vector product cycle calculation
    if ( npuOp == EthosU55NpuOp::Dma )
    {
        // DMA operations have no NPU cycle cost
        cycles.opCycles = 0;
        cycles.macs = 0;
    }
    else if ( OpUsesMacs(npuOp) )
    {
        // MAC operation cycle calculation
        cycleComponents = EstimateMacOpCycles(query);
        cycles.opCycles = cycleComponents.cycles;
        cycles.macs = cycleComponents.macs;
    }
    else if ( npuOp == EthosU55NpuOp::Elementwise )
    {
        // Elementwise operation cycle calculation
        cycleComponents = EstimateElementwiseCycles(query);
        cycles.opCycles = cycleComponents.cycles;
        cycles.macs = 0;
    }
    else if ( npuOp == EthosU55NpuOp::Compound )
    {
        assert(query.type == OpType::Transpose || query.type == OpType::MatMul);
        if ( query.type == OpType::MatMul )
        {
            cycleComponents = EstimateMatMulCycles(query);
            cycles.opCycles = cycleComponents.cycles;
            cycles.macs = cycleComponents.macs;
        }
        else
        {
            // TODO: Measure variable-implementation ops
            // (default estimation based on memory access)
            ElementAccess estimate = MeasureElementAccess(query);
            estimate = ElementTransferToBytes(query, estimate);
            assert(query.ifm[0].memory && query.ofm.memory);
            int64_t fromCycles =
                int64_t(float(estimate.ifmRead[0]) / query.ifm[0].memory->Bandwidth()) + query.ifm[0].memory->ReadLatency();
            int64_t toCycles = int64_t(float(estimate.ofmWrite) / query.ofm.memory->Bandwidth()) + query.ofm.memory->WriteLatency();
            cycles.opCycles = std::max(fromCycles, toCycles);
        }
    }
    else
    {
        assert(false && "Unknown operator cycle costing");
    }

    if ( recordToDb )
    {
        assert(_mainTable != -1);
        EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);

        std::vector<std::string> row = {
            OpUsesMacs(npuOp) ? std::to_string(cycleComponents.macCycles) : "",
            std::to_string(cycleComponents.aoCycles),
            std::to_string(cycleComponents.cmdCycles),
            opConfig ? EnumToString(opConfig->Traversal()) : "",
        };

        auto shapeToStrings = [&row](const std::vector<int> &shape)
        {
            std::transform(shape.begin(), shape.end(), std::back_inserter(row),
                [](int n) -> std::string { return n ? std::to_string(n) : ""; });
        };

        shapeToStrings(ReshapeToNHWC(opConfig ? opConfig->IfmBlock() : Shape()).ToList<int>());
        shapeToStrings(ReshapeToNHWC(opConfig ? opConfig->OfmBlock() : Shape()).ToList<int>());

        _db->AddRow(_mainTable, _nextId, std::move(row));
        _nextId = -1;
    }

    return cycles;
}

int64_t EthosU55Performance::MemToMemCycles(const ArchitectureMemory *dest, const ArchitectureMemory *source, int sizeBytes)
{
    int64_t fromCycles = int64_t(float(sizeBytes) / source->Bandwidth());
    fromCycles += source->ReadLatency();
    int64_t toCycles = int64_t(float(sizeBytes) / dest->Bandwidth());
    toCycles += dest->WriteLatency();
    return std::max(fromCycles, toCycles);
}

namespace
{

Shape GetOfmMicroBlock(const Shape &archUBlock, const Shape &ofmShape, EthosU55NpuOp npuOp, const Kernel *kernel)
{
    // HW Optimisation check
    if ( (archUBlock.Height() == 2) && (npuOp == EthosU55NpuOp::Convolution || npuOp == EthosU55NpuOp::VectorProduct) &&
         (ofmShape.Height() == 1) && (ofmShape.Width() % 2 == 0) &&  // Optimisation only applies for even width tensors
         (kernel->Size().y == 1) )
    {
        return Shape(1, 1, 4, archUBlock.Depth());
    }

    return archUBlock;
}

int64_t EstimateMemoryTransfer(int cores, bool isRead, const ArchitectureMemory *memory, TensorFormat format,
    int elementBits, Shape block, Shape shape, int64_t elementsToTransfer)
{
    int burstLen = 8;

    if ( format == TensorFormat::NHCWB16 )
    {
        int zStride = (shape.Width() * elementBits * 16) / 8;
        if ( zStride == block.Depth() )
        {
            burstLen = elementBits * block.ElementsWC();
        }
        else if ( isRead )
        {
            burstLen = 16 * elementBits * block.Width();
        }
        else
        {
            burstLen = 16 * elementBits * block.Width() * cores;
        }
    }
    else if ( format == TensorFormat::NHWC )
    {
        int xStride = (shape.Depth() * elementBits) / 8;
        if ( isRead )
        {
            if ( xStride == block.Depth() )
            {
                burstLen = elementBits * block.ElementsWC();
            }
            else
            {
                burstLen = elementBits * block.Depth();
            }
        }
        else
        {
            if ( (block.Depth() <= 16) && xStride == block.Depth() )
            {
                burstLen = elementBits * block.ElementsWC();
            }
            else
            {
                burstLen = std::min(std::min(64 * 8, 16 * elementBits * cores), block.Depth() * elementBits);
            }
        }
    }

    int64_t bytesToTransfer = (elementsToTransfer * elementBits) / 8;
    int burstLenBytes = std::min(memory->MaxBurstLength(), burstLen / 8);
    assert(burstLenBytes > 0 && "Burst length cannot be zero");
    return (bytesToTransfer * memory->MaxBurstLength()) / burstLenBytes;
}


int64_t MinimumIfmCycles(const PerformanceQuery &query, int cores)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);

    int ifmBits = DataTypeSizeBits(query.ifm[0].type);  // All inputs expect same bit width
    const int ifmCount = query.ifm[1].shape ? 2 : 1;
    int64_t cyclesIfm = 0;
    for ( int i = 0; i < ifmCount; i++ )
    {
        // Input block HW transfer (only for elements present)
        int64_t ifmElements = Shape::Min(query.ifm[i].shape, opConfig->IfmBlock()).Elements64();
        int64_t cyclesIfmBlk = query.ifm[i].memory->ReadLatency();
        int64_t tx = EstimateMemoryTransfer(cores, true, query.ifm[i].memory, query.ifm[i].format, ifmBits,
            opConfig->IfmBlock(), query.ifm[i].shape, ifmElements);
        cyclesIfmBlk += int64_t(float(tx) / query.ifm[i].memory->Bandwidth());

        cyclesIfm = std::max(cyclesIfm, cyclesIfmBlk);
    }
    return cyclesIfm;
}

int64_t MinimumOfmCycles(const PerformanceQuery &query, int cores)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);

    // Output block HW transfer (only for elements present)
    int ofmBits = DataTypeSizeBits(query.ofm.type);
    int64_t ofmElements = Shape::Min(query.ofm.shape, opConfig->OfmBlock()).Elements64();
    int64_t cyclesOfm = query.ofm.memory->WriteLatency();
    int64_t tx = EstimateMemoryTransfer(
        cores, false, query.ofm.memory, query.ofm.format, ofmBits, opConfig->OfmBlock(), query.ofm.shape, ofmElements);
    cyclesOfm += int64_t(float(tx) / query.ofm.memory->Bandwidth());

    return cyclesOfm;
}

}  // namespace

int64_t EthosU55Performance::EstimateMacCyclesPerBlock(const PerformanceQuery &query)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);
    auto npuOp = _arch->GetHWOp(query.type);
    assert(npuOp != EthosU55NpuOp::None);

    // Clip blocks to FM shapes in case the block boundary exceeds the full FM shape in any dimension.
    // This prevents estimation of microblocks which are never actually processed.
    Shape ifmBlock = Shape::Min(query.ifm[0].shape, opConfig->IfmBlock());
    Shape ofmBlock = Shape::Min(query.ofm.shape, opConfig->OfmBlock());
    Shape ofmUBlock = GetOfmMicroBlock(_arch->OfmUBlock(), query.ofm.shape, npuOp, query.kernel);

    int ifmBits = DataTypeSizeBits(query.ifm[0].type);
    Shape numUBlocks = Shape::DivRoundUp(ofmBlock, ofmUBlock);
    bool use40BitAcc = opConfig->Acc() == EthosU55SHRamElements::SHRAM_Acc40;

    int64_t cyclesDpuBlk = 0;
    int cyclesWb = 32 * ofmUBlock.Depth() / 8;

    int subKernelWidth = s_SubkernelLimits[int(npuOp)].x;
    int subKernelHeight = s_SubkernelLimits[int(npuOp)].y;
    const Point2i kernelSize = query.kernel->Size();
    bool isConvolutionMxN = (npuOp == EthosU55NpuOp::Convolution);

    for ( int x = 0; x < kernelSize.x; x += subKernelWidth )
    {
        for ( int y = 0; y < kernelSize.y; y += subKernelHeight )
        {
            int subKernelElements = std::min(kernelSize.y - y, subKernelHeight);
            subKernelElements *= std::min(kernelSize.x - x, subKernelWidth);

            // Calculate processing cycles
            int numKernelSteps = 0;
            int cycles = 0;
            if ( npuOp == EthosU55NpuOp::Pooling )
            {
                numKernelSteps = 1;
                cycles = std::max(4, subKernelElements) * numUBlocks.Elements();
                if ( !_arch->IsU55_32() )
                {
                    cycles = cycles * (ifmBits / 2);
                }
            }
            else if ( npuOp == EthosU55NpuOp::Depthwise )
            {
                numKernelSteps = DivRoundUp(subKernelElements, 4);
                cycles = 4 * numUBlocks.ElementsWH() * (ifmBits / 8);
                cycles = std::max(cyclesWb, cycles) * numKernelSteps * numUBlocks.Depth();
            }
            else if ( (isConvolutionMxN && opConfig->Traversal() != EthosUTraversal::PartKernel) ||
                      npuOp == EthosU55NpuOp::VectorProduct || npuOp == EthosU55NpuOp::ReduceSum )
            {
                numKernelSteps = subKernelElements;
                cycles = std::max(cyclesWb, 4 * numUBlocks.ElementsWH()) * numKernelSteps * numUBlocks.Depth();
            }
            else
            {
                assert(opConfig->Traversal() == EthosUTraversal::PartKernel);
                int divider = (ifmBits == 16) ? 2 : 4;
                numKernelSteps = DivRoundUp(subKernelElements, divider);
                cycles = std::max(cyclesWb, 4 * numUBlocks.ElementsWH()) * numKernelSteps * numUBlocks.Depth() *
                         DivRoundUp(ifmBlock.Depth(), 8);
            }

            // Calculate delay
            int delayCycles = 0;
            if ( _arch->IsU55_32() )
            {
                int delay = use40BitAcc ? 7 : 3;
                if ( numUBlocks.ElementsWH() == 1 )
                {
                    if ( numUBlocks.Depth() == 1 )
                    {
                        delayCycles = delay * numKernelSteps;
                    }
                    else if ( numKernelSteps > 1 )
                    {
                        delayCycles = delay * (numKernelSteps - 1) * numUBlocks.Depth();
                    }
                }

                if ( (numUBlocks.Width() == 1 || numUBlocks.Height() == 1) && (numUBlocks.Depth() > 1) && use40BitAcc )
                {
                    delayCycles += delay * numUBlocks.Depth();
                }
            }
            else
            {
                int delay = (use40BitAcc && (_arch->_macs <= 128)) ? 3 : 2;

                if ( numUBlocks.ElementsWH() == 1 )
                {
                    if ( numUBlocks.Depth() == 1 )
                    {
                        delayCycles = delay * numKernelSteps;
                    }
                    else if ( numKernelSteps > 1 )
                    {
                        delayCycles = delay * (numKernelSteps - 1) * numUBlocks.Depth();
                    }
                }
            }

            if ( isConvolutionMxN && opConfig->Traversal() == EthosUTraversal::PartKernel )
            {
                delayCycles *= DivRoundUp(ifmBlock.Depth(), 8);
            }

            cyclesDpuBlk += cycles;
            cyclesDpuBlk += delayCycles;
        }
    }

    if ( npuOp == EthosU55NpuOp::Convolution || npuOp == EthosU55NpuOp::VectorProduct || npuOp == EthosU55NpuOp::ReduceSum )
    {
        cyclesDpuBlk *= DivRoundUp(query.ifm[0].shape.Depth(), ifmBlock.Depth());
    }

    cyclesDpuBlk /= _arch->_cores;
    return cyclesDpuBlk;
}

EthosU55Cycles EthosU55Performance::EstimateMacOpCycles(const PerformanceQuery &query)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);
    auto npuOp = _arch->GetHWOp(query.type);
    assert(OpUsesMacs(npuOp));

    // Calculate number of fractional OFM blocks (clipped to OFM shape) and aligned to microblocks
    Shape ofmBlock = Shape::Min(query.ofm.shape, opConfig->OfmBlock());
    Shape ofmUBlock = GetOfmMicroBlock(_arch->OfmUBlock(), query.ofm.shape, npuOp, query.kernel);
    int uBlocksInOfmBlock = Shape::DivRoundUp(ofmBlock, ofmUBlock).Elements();
    assert(uBlocksInOfmBlock > 0);
    double numOfmBlks = double(Shape::DivRoundUp(query.ofm.shape, ofmUBlock).Elements()) / uBlocksInOfmBlock;

    // Estimate AO cycles
    const double aoCyclesPerElem = EstimateAOCyclesPerElement(query);
    const double aoComputeCyclesPerBlock = std::ceil(aoCyclesPerElem * ofmBlock.Elements());

    // Estimate scale and bias read cycles if present
    double biasCyclesPerBlock = 0;
    if ( (npuOp == EthosU55NpuOp::Convolution || npuOp == EthosU55NpuOp::Depthwise || npuOp == EthosU55NpuOp::VectorProduct) &&
         query.constShape.Size() > 0 && query.constShape.Depth() > 0 )
    {
        auto *fromMem = query.weightStagingMemory ? query.weightStagingMemory : query.constMemory;
        biasCyclesPerBlock = double(10) * ofmBlock.Depth() * fromMem->ReadLatency() / 256;
    }
    const double aoCyclesPerBlock = std::max(aoComputeCyclesPerBlock, biasCyclesPerBlock);

    // Estimate MAC cycles
    const double macCyclesPerBlock = EstimateMacCyclesPerBlock(query);

    // Estimate the command issuing limit cycles
    int64_t ifmBlockCycles = MinimumIfmCycles(query, _arch->_cores);
    int64_t ofmBlockCycles = MinimumOfmCycles(query, _arch->_cores);
    int64_t minMemCycles = (numOfmBlks > 1) ? std::abs(ofmBlockCycles - ifmBlockCycles) : 0;
    const double cmdIssueLimitCycles = (minMemCycles + macCyclesPerBlock + aoCyclesPerBlock) / 4;  // Per DPU

    // Estimate full Op cycles
    const double balancedMacCyclesPerBlock = std::max(macCyclesPerBlock, cmdIssueLimitCycles);
    const double balancedAoCyclesPerBlock = std::max(aoCyclesPerBlock, cmdIssueLimitCycles);
    int64_t totalCycles = 0;
    if ( balancedMacCyclesPerBlock > balancedAoCyclesPerBlock )
    {
        totalCycles = int64_t(balancedMacCyclesPerBlock * numOfmBlks);
        if ( query.scheduling & OpScheduling::Last ) totalCycles += balancedAoCyclesPerBlock;
    }
    else
    {
        totalCycles = balancedAoCyclesPerBlock * numOfmBlks + balancedMacCyclesPerBlock;
    }

    if ( query.scheduling & OpScheduling::Last ) totalCycles += ofmBlockCycles;
    if ( query.scheduling & OpScheduling::First ) totalCycles += ifmBlockCycles;

    int64_t totalMacs = int64_t(query.kernel->ElementsWH()) * query.ofm.shape.Elements64();
    if ( (npuOp != EthosU55NpuOp::Depthwise) && (npuOp != EthosU55NpuOp::Pooling) )
    {
        totalMacs *= query.ifm[0].shape.Depth();
    }

    const int64_t totalMacCycles = macCyclesPerBlock * numOfmBlks + aoCyclesPerBlock;
    const int64_t totalAoCycles = aoComputeCyclesPerBlock * numOfmBlks + macCyclesPerBlock;

    EthosU55Cycles cycleComponents;
    cycleComponents.cycles = totalCycles;
    cycleComponents.macCycles = totalMacCycles;
    cycleComponents.aoCycles = totalAoCycles;
    cycleComponents.cmdCycles = int64_t(cmdIssueLimitCycles);
    cycleComponents.macs = totalMacs;

    return cycleComponents;
}

EthosU55Cycles EthosU55Performance::EstimateElementwiseCycles(const PerformanceQuery &query)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);
    assert(_arch->GetHWOp(query.type) == EthosU55NpuOp::Elementwise);

    auto ofmShape =
        (query.ofm.format == TensorFormat::NHCWB16) ? Shape::RoundAway(query.ofm.shape, Shape(1, 1, 1, 16)) : query.ofm.shape;
    const int64_t elements = ofmShape.Elements64();

    // Estimate AO cycles
    const double aoCyclesPerElem = EstimateAOCyclesPerElement(query);
    const double aoCycles = std::ceil(aoCyclesPerElem * elements);

    // Estimate the command issuing limit cycles
    const int ofmBlockElements = opConfig->OfmBlock().Elements();
    assert(ofmBlockElements > 0);
    // Assumes overlapped I/O
    const double blockCycles = std::max(MinimumOfmCycles(query, _arch->_cores), MinimumIfmCycles(query, _arch->_cores));
    const double cmdCyclesPerElem = (blockCycles / ofmBlockElements + aoCyclesPerElem) / 4.0;  // per DPU
    const double cmdIssueLimitCycles = std::ceil(cmdCyclesPerElem * elements);

    const int64_t totalCycles = std::max(cmdIssueLimitCycles, aoCycles);

    EthosU55Cycles cycleComponents;
    cycleComponents.cycles = totalCycles;
    cycleComponents.aoCycles = int64_t(aoCycles);
    cycleComponents.cmdCycles = int64_t(cmdIssueLimitCycles);
    cycleComponents.macCycles = 0;
    cycleComponents.macs = 0;
    return cycleComponents;
}

EthosU55Cycles EthosU55Performance::EstimateMatMulCycles(const PerformanceQuery &query)
{
    // Query the cost of individual parts of the matmul implementation
    EthosU55OpConfig *config = static_cast<EthosU55OpConfig *>(query.config);
    PerformanceQuery subQuery = query;

    // Mul cost
    subQuery.type = OpType::Mul;
    subQuery.config = config->PrevConfig();
    subQuery.ofm.shape = query.ifm[0].shape;
    subQuery.ifm[1].shape = query.ifm[0].shape;
    subQuery.ofm.type = DataType::Int32;
    subQuery.ofm.memory = query.tmpMemory;
    EthosU55Cycles mulCost = EstimateElementwiseCycles(subQuery);

    // ReduceSum cost
    subQuery.type = OpType::ReduceSum;
    subQuery.config = config;
    subQuery.ifm[1].shape = Shape();
    subQuery.ifm[0].memory = query.tmpMemory;
    subQuery.ofm.shape = subQuery.ofm.shape.WithDepth(1);
    subQuery.ofm.type = query.ofm.type;
    subQuery.ofm.memory = query.ofm.memory;
    EthosU55Cycles sumCost = EstimateMacOpCycles(subQuery);

    // Repeat for every column of the ofm
    int cols = query.ifm[1].shape.Width();
    EthosU55Cycles cycles{};
    cycles.macs = (mulCost.macs + sumCost.macs) * cols;
    cycles.cycles = (mulCost.cycles + sumCost.cycles) * cols;
    cycles.aoCycles = (mulCost.aoCycles + sumCost.aoCycles) * cols;
    cycles.cmdCycles = (mulCost.cmdCycles + sumCost.cmdCycles) * cols;
    cycles.macCycles = (mulCost.macCycles + sumCost.macCycles) * cols;

    return cycles;
}

double EthosU55Performance::EstimateAOCyclesPerElement(const PerformanceQuery &query)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);
    auto npuOp = _arch->GetHWOp(query.type);
    assert(npuOp != EthosU55NpuOp::None);

    int ifmBits = DataTypeSizeBits(query.ifm[0].type);
    int ofmBits = DataTypeSizeBits(query.ofm.type);

    size_t outputPerfIndex = 0;
    if ( (npuOp == EthosU55NpuOp::Elementwise) && (ifmBits == 32) )
    {
        // Unary op else Binary op
        outputPerfIndex = query.ifm[1].shape ? 1 : 0;
    }
    else if ( query.type == OpType::Mul && ofmBits == 32 )
    {
        outputPerfIndex = 2;
    }
    else if ( (query.type == OpType::Mul) || ((npuOp != EthosU55NpuOp::Elementwise) && opConfig->Acc() == EthosU55SHRamElements::SHRAM_Acc40) )
    {
        outputPerfIndex = 3;
    }
    else if ( query.type == OpType::Add || query.type == OpType::Sub )
    {
        if ( false )
        {
            // Simple Add/Sub
            outputPerfIndex = 4;
        }
        else
        {
            // Advanced Add/Sub TODO: Add as perf selection as operator variant
            outputPerfIndex = 5;
        }
    }
    else if ( query.type == OpType::MaxPool )
    {
        outputPerfIndex = 6;
    }
    else
    {
        outputPerfIndex = 7;
    }

    size_t activationPerfIndex = 2;

    EthosU55OpGroup *opGroup = static_cast<EthosU55OpGroup *>(query.opGroup);
    if ( opGroup )
    {
        auto activation = opGroup->begin() + 1;
        if ( activation != opGroup->end() )
        {
            OpType activationType = activation->type;
            if ( activationType == OpType::Sigmoid || activationType == OpType::Tanh || activationType == OpType::LUT )
            {
                activationPerfIndex = 0;
            }
            else if ( activationType == OpType::Relu || activationType == OpType::Relu0To1 || activationType == OpType::Relu6 || activationType == OpType::ReluN1To1 )
            {
                activationPerfIndex = 1;
            }
            else
            {
                activationPerfIndex = 2;
            }
        }
    }

    assert(outputPerfIndex < std::size(_perfInfo->outputCycles) && activationPerfIndex < std::size(_perfInfo->activationCycles));
    return std::max(_perfInfo->outputCycles[outputPerfIndex], _perfInfo->activationCycles[activationPerfIndex]);
}

ElementAccess EthosU55Performance::MeasureElementAccess(const PerformanceQuery &query)
{
    ElementAccess access;
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);
    auto npuOp = _arch->GetHWOp(query.type);
    assert(npuOp != EthosU55NpuOp::None);

    Shape ifmBlock = Shape::Min(query.ifm[0].shape, opConfig->IfmBlock());
    Shape ofmBlock = Shape::Min(query.ofm.shape, opConfig->OfmBlock());

    Shape ifmRounding = _arch->GetStorageRounding(query.ifm[0].format);
    Shape ofmRounding = _arch->GetStorageRounding(query.ofm.format);

    // Number of ofm blocks in the overall output shape
    Shape ofmBlocks = Shape::DivRoundUp(query.ofm.shape, ofmBlock);

    int ofmBlockDepth = ofmBlock.Depth();
    if ( npuOp == EthosU55NpuOp::Depthwise || npuOp == EthosU55NpuOp::Pooling )
    {
        ofmBlocks = ofmBlocks.WithDepth(1);
        ofmBlockDepth = query.ifm[0].shape.Depth();
    }

    // Convolution & pooling
    if ( OpUsesMacs(npuOp) )
    {
        // Number of sub kernels
        int subKernelWidth = s_SubkernelLimits[int(npuOp)].x;
        int subKernelHeight = s_SubkernelLimits[int(npuOp)].y;
        int subkernels = DivRoundUp(query.kernel->Size().x, subKernelWidth) * DivRoundUp(query.kernel->Size().y, subKernelHeight);

        int ifmFetch =
            (Shape::RoundAway(ifmBlock, ifmRounding).ElementsWH() * Shape::RoundAway(query.ifm[0].shape, ifmRounding).Depth());

        int kernelRead = query.kernel->Size().AreaXY();
        if ( (npuOp != EthosU55NpuOp::Depthwise) && (npuOp != EthosU55NpuOp::Pooling) )
        {
            kernelRead *= query.ifm[0].shape.Depth();
        }

        int ofmBlockCount = ofmBlocks.Elements();

        access.ifmRead[0] = ifmFetch * subkernels * ofmBlockCount;

        if ( (npuOp != EthosU55NpuOp::Pooling) && (npuOp != EthosU55NpuOp::ReduceSum) )
        {
            int weightFetch = kernelRead * ofmBlockDepth * ofmBlockCount;
            access.constRead[0] = weightFetch;
            access.constRead[1] = query.ofm.shape.Depth();  // Scales & biases
            access.weightsRefetch = ofmBlocks.ElementsWH();
        }
    }
    else if ( npuOp == EthosU55NpuOp::Elementwise )
    {
        // IFM1 is scalar
        if ( query.ifm[0].shape.Elements64() == 1 )
        {
            if ( DataTypeSizeBits(query.ifm[0].type) > 8 )  // IFM1 is a non 8-bit scalar
            {
                access.ifmRead[0] = Shape::RoundAway(query.ifm[0].shape, ifmRounding).Elements64();
            }
            else if ( query.ifm[1].shape.Elements64() > 0 )
            {
                access.ifmRead[1] = Shape::RoundAway(query.ofm.shape, ifmRounding).Elements64();
            }
        }
        else  // IFM1 is not scalar
        {
            access.ifmRead[0] = Shape::RoundAway(query.ofm.shape, ifmRounding).Elements64();
            if ( query.ifm[1].shape.Elements64() > 0 )
            {
                // IFM2 is not scalar
                if ( query.ifm[1].shape.Elements64() > 1 )
                {
                    access.ifmRead[1] = access.ifmRead[0];
                }
                else if ( DataTypeSizeBits(query.ifm[1].type) > 8 )  // IFM2 is a non 8-bit scalar
                {
                    access.ifmRead[1] = Shape::RoundAway(query.ifm[1].shape, ifmRounding).Elements64();
                }
            }
        }
    }
    else if ( query.type == OpType::Transpose )
    {
        access.ifmRead[0] = query.ifm[0].shape.Elements64();
    }
    else if ( query.type == OpType::MatMul )
    {
        // Requires pretransposed operand
        int cols = query.ifm[1].shape.Width();
        access.ifmRead[0] = query.ifm[0].shape.Elements64() * cols;
        access.ifmRead[1] = query.ifm[1].shape.Elements64();
        access.tmpRead = access.tmpWrite = access.ifmRead[0];
    }
    else
    {
        assert(false);
    }

    access.ofmWrite = Shape::RoundAway(query.ofm.shape, ofmRounding).Elements64();

    return access;
}


ElementAccess EthosU55Performance::ElementTransferToBytes(const PerformanceQuery &query, const ElementAccess &access)
{
    EthosU55OpConfig *opConfig = static_cast<EthosU55OpConfig *>(query.config);

    ElementAccess result = access;

    // IFM bytes transferred
    const int ifmCount = query.ifm[1].shape ? 2 : 1;
    for ( int i = 0; i < ifmCount; i++ )
    {
        int ifmBits = DataTypeSizeBits(query.ifm[i].type);
        result.ifmRead[i] = EstimateMemoryTransfer(_arch->_cores, true, query.ifm[i].memory, query.ifm[i].format,
            ifmBits, opConfig->IfmBlock(), query.ifm[i].shape, access.ifmRead[i]);
    }

    // OFM bytes transferred
    result.ofmWrite = EstimateMemoryTransfer(_arch->_cores, false, query.ofm.memory, query.ofm.format,
        DataTypeSizeBits(query.ofm.type), opConfig->OfmBlock(), query.ofm.shape, access.ofmWrite);

    // Use encoded information from query to estimate weight reads if present
    result.constRead[0] = result.constRead[1] = 0;
    if ( query.encodedWeightSize )
    {
        result.constRead[0] = access.weightsRefetch * query.encodedWeightSize;
        result.constRead[1] = access.weightsRefetch * query.encodedScaleSize;
        result.weightsRefetch = 1;
    }

    return result;
}

int64_t EthosU55Performance::WeightDecodeCycles(
    const PerformanceQuery &, const WeightStats &weights, Flags<WeightFormat> format, ArchitectureMemory *weightsMemory)
{
    if ( _db && _nextId != -1 )
    {
        assert(_wdTable != -1);
        _db->AddRow(_wdTable, _nextId, {""});
        _nextId = -1;
    }
    int64_t dmaCycles = int64_t(float(weights.encodedSize) / weightsMemory->Bandwidth());
    dmaCycles += weightsMemory->ReadLatency();
    return dmaCycles;
}

void EthosU55Performance::InitDatabase(Database *optDB)
{
    _db = optDB;
    _mainTable = _db->AddTable("perf_debug_main");
    _wdTable = _db->AddTable("perf_debug_wd");

    std::vector<std::string> columns = {
        "mac_cycles",
        "ao_cycles",
        "cmd_cycles",
        "traversal",
    };

    std::vector<std::string> shapes = {"ifm_block", "ofm_block"};

    for ( auto &shape : shapes )
    {
        columns.push_back(shape + "_n");
        columns.push_back(shape + "_h");
        columns.push_back(shape + "_w");
        columns.push_back(shape + "_c");
    }
    _db->AddColumns(_mainTable, std::move(columns));
    _db->AddColumns(_wdTable, {"wd_cycles"});
}

void EthosU55Performance::RecordToDB(int opId)
{
    if ( _db )
    {
        _nextId = opId;
    }
}

int64_t EthosU55Performance::MinReadCycles(const ArchitectureMemory *mem, int64_t size, TensorUsage usage, OpType type, bool fastWeights)
{
    auto transferCycles = size / double(mem->Bandwidth());
    // Add on latency since this function returns the cycle count for the transfer itself which is not necessarily the
    // same as the cycle count that the operation attributes to this transfer.
    return transferCycles + mem->ReadLatency();
}

int64_t EthosU55Performance::MinWriteCycles(const ArchitectureMemory *mem, int64_t size)
{
    auto transferCycles = size / double(mem->Bandwidth());
    return transferCycles + mem->WriteLatency();
}

enum class TransferGroup
{
    FeatureMaps,
    Weights,
    Scales,
};

std::unordered_map<const ArchitectureMemory *, AccessCycles>
EthosU55Performance::MeasureAccessCycles(const PerformanceQuery &query, const ElementAccess &byteAccess)
{
    std::unordered_map<const ArchitectureMemory *, AccessCycles> memoryAccessCycles;
    std::unordered_map<const ArchitectureMemory *, std::unordered_map<TransferGroup, int64_t>> transferBytes;
    // IFM
    transferBytes[query.ifm[0].memory][TransferGroup::FeatureMaps] += byteAccess.ifmRead[0];
    // IFM2
    if ( !query.ifm[1].shape.IsEmpty() )
    {
        transferBytes[query.ifm[1].memory][TransferGroup::FeatureMaps] += byteAccess.ifmRead[1];
    }
    // OFM
    transferBytes[query.ofm.memory][TransferGroup::FeatureMaps] += byteAccess.ofmWrite;

    if ( query.constMemory )
    {
        // Weights
        if ( query.weightStagingMemory )
        {
            // Concurrent DMA Weights
            auto nonPreBufferedWeightsSize = std::max(int64_t(query.encodedWeightSize) - int64_t(query.firstWeightDMASize), int64_t(0));
            transferBytes[query.constMemory][TransferGroup::Weights] += nonPreBufferedWeightsSize;
            transferBytes[query.weightStagingMemory][TransferGroup::Weights] += nonPreBufferedWeightsSize;
            transferBytes[query.weightStagingMemory][TransferGroup::Weights] += byteAccess.constRead[0];
        }
        else
        {
            transferBytes[query.constMemory][TransferGroup::Weights] += byteAccess.constRead[0];
        }
        // Scales
        transferBytes[query.constMemory][TransferGroup::Scales] += byteAccess.constRead[1];
    }
    // DMA
    if ( query.tmpMemory )
    {
        transferBytes[query.tmpMemory][TransferGroup::FeatureMaps] += byteAccess.tmpRead;
        transferBytes[query.tmpMemory][TransferGroup::FeatureMaps] += byteAccess.tmpWrite;
    }

    for ( auto &[mem, groups] : transferBytes )
    {
        AccessCycles accessCycles;
        int64_t totalBytes = 0;
        for ( auto &group : groups )
        {
            totalBytes += group.second;
        }

        accessCycles.fmAccessCycles = groups.count(TransferGroup::FeatureMaps) ? groups[TransferGroup::FeatureMaps] / mem->Bandwidth() : 0;
        accessCycles.weightsAccessCycles = groups.count(TransferGroup::Weights) ? groups[TransferGroup::Weights] / mem->Bandwidth() : 0;
        accessCycles.scalesAccessCycles = groups.count(TransferGroup::Scales) ? groups[TransferGroup::Scales] / mem->Bandwidth() : 0;
        accessCycles.totalAccessCycles = totalBytes / mem->Bandwidth();
        memoryAccessCycles[mem] = accessCycles;
    }

    return memoryAccessCycles;
}

}  // namespace regor
