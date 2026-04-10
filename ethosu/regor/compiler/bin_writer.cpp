//
// SPDX-FileCopyrightText: Copyright 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// Copyright 2026 NXP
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

#include "bin_writer.hpp"

#include "common/logging.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <set>

#include "include/regor.h"


namespace regor
{

std::pair<std::unique_ptr<const uint8_t[]>, size_t> BinWriter::Serialise(
    const std::vector<std::unique_ptr<Graph>> &graphs,
    const std::vector<TensorAddressMap> &tensor_address_maps)
{
    if ( graphs.size() != 1 )
    {
        throw std::invalid_argument("BinWriter expects 1 graph");
    }
    const auto &graph = graphs[0];

    std::vector<Operation *> operations;
    graph->GetAllOperations(operations);
    if ( operations.size() != 1 )
    {
        throw std::invalid_argument("BinWriter expects graph with 1 operation");
    }

    if ( tensor_address_maps.size() != 1 )
    {
        throw std::invalid_argument("BinWriter expects 1 tensor address map");
    }
    const auto &tensor_address_map = tensor_address_maps[0];

    const Operation *customNpuOp = operations[0];
    if ( customNpuOp->Type() != OpType::CustomNpuOp )
    {
        throw std::invalid_argument("BinWriter expects graph with 1 CustomNpuOp");
    }

    // Get command stream tensor (Params[0])
    auto commandStreamTensor = GetCommandStreamTensor(customNpuOp);
    auto cmsData = commandStreamTensor->View().Buffer()->Data<uint8_t>();
    auto cmsSize = commandStreamTensor->View().Buffer()->Size();

    // Get weights tensor (Params[1])
    auto weightsTensor = GetWeightsTensor(customNpuOp);
    const uint8_t *weightsData = nullptr;
    size_t weightsSize = 0;
    if ( weightsTensor && weightsTensor->View().HasBuffer() )
    {
        weightsData = weightsTensor->View().Buffer()->Data<uint8_t>();
        weightsSize = weightsTensor->View().Buffer()->Size();
    }

    // Build tensor offsets array
    auto tensorOffsets = BuildTensorOffsets(graph.get(), tensor_address_map);
    size_t tensorOffsetsSize = tensorOffsets.size() * sizeof(int32_t);

    // Calculate total size and offsets
    constexpr size_t headerSize = sizeof(BinHeader);
    size_t cmsOffset = headerSize;
    size_t weightsOffset = cmsOffset + cmsSize;
    // Align weights to 16 bytes
    weightsOffset = (weightsOffset + 15) & ~15;
    size_t tensorOffsetsOffset = weightsOffset + weightsSize;
    // Align tensor offsets to 16 bytes
    tensorOffsetsOffset = (tensorOffsetsOffset + 15) & ~15;
    size_t totalSize = tensorOffsetsOffset + tensorOffsetsSize;

    // Allocate output buffer
    auto output = std::make_unique<uint8_t[]>(totalSize);
    std::memset(output.get(), 0, totalSize);

    // Build header
    BinHeader header;
    std::memset(&header, 0, sizeof(header));
    std::memcpy(header.magic, "BIN1", 4);
    header.version = 1;
    header.cms_offset = static_cast<uint32_t>(cmsOffset);
    header.cms_size = static_cast<uint32_t>(cmsSize);
    header.weights_offset = static_cast<uint32_t>(weightsOffset);
    header.weights_size = static_cast<uint32_t>(weightsSize);
    header.tensor_offsets_offset = static_cast<uint32_t>(tensorOffsetsOffset);
    header.tensor_offsets_size = static_cast<uint32_t>(tensorOffsetsSize);
    header.num_tensors = static_cast<uint32_t>(tensorOffsets.size());

    // Calculate arena size (max offset + some buffer)
    int32_t maxOffset = 0;
    for ( int32_t offset : tensorOffsets )
    {
        if ( offset > maxOffset )
        {
            maxOffset = offset;
        }
    }
    // Estimate arena size: max offset + 64KB scratch
    header.arena_size = static_cast<uint32_t>(maxOffset + 65536);

    // Copy header
    std::memcpy(output.get(), &header, headerSize);

    // Copy command stream data
    if ( cmsSize > 0 )
    {
        std::memcpy(output.get() + cmsOffset, cmsData, cmsSize);
    }

    // Copy weights data
    if ( weightsSize > 0 )
    {
        std::memcpy(output.get() + weightsOffset, weightsData, weightsSize);
    }

    // Copy tensor offsets
    if ( tensorOffsetsSize > 0 )
    {
        std::memcpy(output.get() + tensorOffsetsOffset, tensorOffsets.data(), tensorOffsetsSize);
    }

    LOG_TRACE0("BinWriter: total_size={} bytes, cms={}(+{}), weights={}(+{}), offsets={}(+{}), num_tensors={}, arena_size={}",
        totalSize, cmsSize, cmsOffset, weightsSize, weightsOffset, tensorOffsetsSize, tensorOffsetsOffset,
        header.num_tensors, header.arena_size);

    return {std::move(output), totalSize};
}

const Tensor *BinWriter::GetCommandStreamTensor(const Operation *customNpuOp)
{
    auto conn = customNpuOp->Input(MakeTensorUsage(TensorUsage::Params, 0));
    if ( !conn )
    {
        throw std::runtime_error("BinWriter: CustomNpuOp missing Params[0] (command stream)");
    }
    return conn->tensor.get();
}

const Tensor *BinWriter::GetWeightsTensor(const Operation *customNpuOp)
{
    auto conn = customNpuOp->Input(MakeTensorUsage(TensorUsage::Params, 1));
    if ( !conn )
    {
        return nullptr;  // Weights are optional
    }
    return conn->tensor.get();
}

std::vector<int32_t> BinWriter::BuildTensorOffsets(
    const Graph *graph,
    const TensorAddressMap &tensor_address_map)
{
    // Build tensor offsets in vela order:
    // Index 0: CMS (not in arena, -1)
    // Index 1: Weights (not in arena, -1)
    // Index 2: Scratch
    // Index 3: ScratchFast
    // Index 4: Input
    // Index 5: Output

    std::vector<int32_t> offsets;

    // Index 0: CMS - not in arena
    offsets.push_back(-1);

    // Index 1: Weights - not in arena
    offsets.push_back(-1);

    // Index 2 & 3: Scratch - find scratch tensors
    int32_t scratch_offset = -1;
    int32_t scratch_fast_offset = -1;

    // Get graph input/output tensor IDs
    std::set<UniqueId> input_output_ids;
    for ( const auto &input : graph->Inputs() )
    {
        input_output_ids.insert(input->Uid());
    }
    for ( const auto &output : graph->Outputs() )
    {
        input_output_ids.insert(output->Uid());
    }

    for ( const auto &pair : tensor_address_map )
    {
        UniqueId tensorId = pair.first;
        const MemUsageAddress &memAddr = pair.second;
        Address addr = memAddr.address;

        // Check if this tensor is NOT a graph input or output
        if ( input_output_ids.find(tensorId) == input_output_ids.end() )
        {
            // This is a scratch tensor
            if ( scratch_offset < 0 )
            {
                scratch_offset = static_cast<int32_t>(addr);
            }
            else if ( scratch_fast_offset < 0 )
            {
                scratch_fast_offset = static_cast<int32_t>(addr);
            }
        }
    }

    // Index 2: Scratch
    offsets.push_back(scratch_offset);

    // Index 3: ScratchFast
    offsets.push_back(scratch_fast_offset);

    // Index 4: Input - find input tensor by graph->Inputs()
    int32_t input_offset = -1;
    if ( !graph->Inputs().empty() )
    {
        UniqueId inputId = graph->Inputs()[0]->Uid();
        for ( const auto &pair : tensor_address_map )
        {
            if ( pair.first == inputId )
            {
                input_offset = static_cast<int32_t>(pair.second.address);
                break;
            }
        }
    }
    offsets.push_back(input_offset);

    // Index 5: Output - find output tensor by graph->Outputs()
    int32_t output_offset = -1;
    if ( !graph->Outputs().empty() )
    {
        UniqueId outputId = graph->Outputs()[0]->Uid();
        for ( const auto &pair : tensor_address_map )
        {
            if ( pair.first == outputId )
            {
                output_offset = static_cast<int32_t>(pair.second.address);
                break;
            }
        }
    }
    offsets.push_back(output_offset);

    return offsets;
}

}  // namespace regor
