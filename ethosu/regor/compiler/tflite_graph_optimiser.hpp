//
// SPDX-FileCopyrightText: Copyright 2021-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

#pragma once

#include "common/logging.hpp"

#include "architecture/architecture.hpp"
#include "common/scaling.hpp"
#include "graph.hpp"
#include "graph_optimiser.hpp"
#include "op_type.hpp"
#include "operation.hpp"
#include "softmax.hpp"
#include "tensor.hpp"
#include "tflite/tflite_supported_operators.hpp"

#include <fixedpoint/fixedpoint.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace regor
{
// Sigmoid clamp (-8, 8)
static double ClampSigmoid8(double value)
{
    return ClampSigmoid(value, 8.0);
};

enum class PadAxis : int
{
    Top = 6,
    Bottom = 5,
    Left = 4,
    Right = 3,
    Near = 2,
    Far = 1,
};

/// <summary>
/// TFLite Graph optimiser
/// </summary>
class TFLiteGraphOptimiser : public GraphOptimiser
{
    using OpRewriteFunction = Operation *(TFLiteGraphOptimiser::*)(Graph *, Operation *);
    using TensorRewriteFunction = Tensor *(TFLiteGraphOptimiser::*)(Graph *, Tensor *);
    using GraphOptStepArray = std::vector<RewriteFunctions<TFLiteGraphOptimiser>>;

private:
    std::unique_ptr<Softmax> _softmax;
    std::unique_ptr<TfLiteSupportedOperators> _supportedOps;

    // utility functions

    // Multiplies int with QuantizedScale with rounding.
    int MultiplyByQuantizedMultiplier(int x, QuantizedScale quantScale);

    Operation *MakeMulWithConstTensor(const std::string &name, const TensorConnection &ifmConn,
        const TensorConnection &ofmConn, const std::shared_ptr<Tensor> &constTens, const Quantization &quantization);

    // Helper function for converting operations
    Operation *MakeOperation(OpType opType, const TensorConnection *ifm0Conn, const TensorConnection *ifm1Conn, const TensorConnection *ofmConn);

    // Converts 16-bit Leaky ReLU
    Operation *ConvertLeakyRelu16bit(TensorConnection &ifmConn, TensorConnection &ofmConn, Operation *operation);

    // Get axis parameter for operator
    int GetAxis(const Operation *const operation);
    // Creates MemoryCopy operation for the given ifm/ofm and write offset.
    std::shared_ptr<Operation> MakeMemoryCopyForConcat(
        const TensorConnection *const ofmConn, const TensorConnection *const ifmConn, const Shape &writeOffset);

    Operation *MakeDepthwiseMeanOp(const TensorConnection *ifmConn, const Shape &ifmShape4D, const Shape &readShape,
        const Shape &readOffset, const Shape &ofmShape4D, int w, int h, const std::string &name, std::shared_ptr<Tensor> &weightTensor,
        std::shared_ptr<Tensor> biasTensor, const Quantization &ifmQuant, const Quantization &weightQuant, const Quantization &ofmQuant);

    // Converts int16 Tanh/Sigmoid to LUT16
    Operation *ConvertTanhSigmoidToLUT16(Operation *const op);

    // Rewrite functions
    Operation *LowerVariables(Graph *const graph, Operation *const operation);
    Operation *SupportedOperatorChecks(Graph *const graph, Operation *const operation);
    Operation *ClampActivations(Graph *const graph, Operation *const operation);
    Operation *ConvertConvolutionGroup(Graph *const graph, Operation *const operation);
    Operation *ConvertGeluToLUT(Graph *const graph, Operation *const operation);
    Operation *ConvertEluToLUT(Graph *const graph, Operation *const operation);
    Operation *ConvertExpToLUT(Graph *const graph, Operation *const operation);
    Operation *ConvertLogToLUT(Graph *const graph, Operation *const operation);
    Operation *ConvertSqrtToLUT(Graph *const graph, Operation *const operation);
    Operation *RewriteDequantizeSqrtQuantize(Graph *const graph, Operation *const operation);
    Operation *MergeDequantizeLUTQuantize(Graph *const graph, Operation *const operation);
    Operation *RewritePack(Graph *const graph, Operation *const operation);
    Operation *RewriteUnpack(Graph *const graph, Operation *const operation);
    Operation *RewriteSlice(Graph *const graph, Operation *const operation);
    Operation *RewriteStridedSlice(Graph *const graph, Operation *const operation);
    Operation *ConvertReverse(Graph *const graph, Operation *const operation);
    Operation *ConvertGather(Graph *const graph, Operation *const operation);
    Operation *ConvertScatter(Graph *const graph, Operation *const operation);
    Operation *ConvertResize(Graph *const graph, Operation *const operation);
    Operation *ConvertTranspose(Graph *const graph, Operation *const operation);
    Operation *ConvertReduceMinMaxAnyAll(Graph *const graph, Operation *const operation);

    // RewriteBatchMatMul must be called before rewrite of transpose
    Operation *CreateTileOp(const TensorConnection *ifm, const Shape &ofmShape);
    Operation *CreateTransposeForMatMul(const std::shared_ptr<Tensor> &ifm, const Shape &ofmShape);
    Operation *RewriteBatchMatMul(Graph *const, Operation *const operation);
    Operation *RewriteSpaceToBatchConvBatchToSpace(Graph *const, Operation *const operation);
    Operation *FixupDilationGT2(Graph *const, Operation *const operation);
    Operation *FixupBias(Graph *const, Operation *const operation);

    // Rewrite FullyConnect with dynamic weights to MatMul
    Operation *RewriteFullyConnectDynamic(Graph *const, Operation *const operation);

    Operation *CreateCastToInt32(const TensorConnection *ifmConn);
    Operation *RewriteSquaredDifference(Graph *const, Operation *const operation);

    Operation *ConvertSoftmaxOps(Graph *const graph, Operation *const operation);

    Operation *ConvertLstmOps(Graph *const graph, Operation *const operation);

    Operation *ConvertMeanOps(Graph *const, Operation *const operation);

    // Converts int8/uint8 Sigmoid and Tanh to a LUT based solution
    Operation *ConvertTanhSigmoidToLUT(Graph *const, Operation *const operation);

    // Convert PReLU to (ReLU + Minimum + Mul + Add)
    Operation *ConvertPrelu(Graph *const graph, Operation *const operation);

    // Converts Leaky ReLU when needed (LUT based solution or mul + max).
    Operation *ConvertLeakyRelu(Graph *const graph, Operation *const operation);

    // Converts HardSwish to a LUT based solution.
    Operation *ConvertHardSwishToLUT(Graph *const graph, Operation *const operation);

    // Converts 8-bit LeakyRelu to a LUT based solution.
    Operation *Convert8bitLeakyReluToLUT(Graph *const graph, Operation *const operation, float alpha);

    // Converts RSqrt into a LUT based solution.
    Operation *ConvertRSqrtToLUT(Graph *const graph, Operation *const operation);

    int GetPadValue(BufferReader<int> &padValues, int dimensions, PadAxis axis);

    BufferReader<int> GetPadValuesFromTensor(const std::shared_ptr<Tensor> tensor);

    // Based on explicit padding provided in a PAD operation, returns adjusted value for
    // padAfter that provides equivalent results when used with explicit padding
    int CalcPadAfter(int inputSize, int stride, int filterSize, int padBefore, int padAfter);

    // Lower PadV2 to TOSA Pad
    Operation *ConvertPadV2(Graph *const graph, Operation *const operation);

    // Converts a Less[Equal] operator to a Greater[Equal] operator with swapped inputs
    Operation *ConvertLess(Graph *const graph, Operation *const operation);

    void MakeMemoryCopyForMirrorPad(const Operation *operation, TensorConnection *ifmConn, const Shape &readShape,
        const Shape &readOffset, TensorConnection *ofmConn, const Shape &writeShape, const Shape &writeOffset, ReverseType reverseAxis);

    // Rewrites MIRROR_PAD operator to a MemoryCopy that copies the IFM to the OFM
    // followed by up to 4 MemoryCopy operators that append the padding at the borders.
    Operation *ConvertMirrorPad(Graph *const graph, Operation *const operation);

    // Rewrites zero point as expected by reference
    Operation *ConvertZeroPoint(Graph *const graph, Operation *const operation);

    // Legalizes asymmetric quantization, i.e. non zero zero-point, if required by hardware
    Operation *LegalizeAsymmetricQuantization(Graph *const graph, Operation *const operation);

    // Converts Quantize operation with TFLite quantization on ifm and ofm to have explicit quantization on ofm only.
    Operation *ConvertQuantizationToExplicit(Graph *const graph, Operation *const operation);

    // Converts TFLite SAME/VALID padding to GraphIR format
    Operation *RewriteTransposeConvPadding(Graph *const graph, Operation *const operation);

    // Converts Concat to a series of MemoryCopy operations
    Operation *RewriteConcat(Graph *const graph, Operation *const operation);

public:
    // The graph optimisation steps.
    // Order matters, array of rewrites processed in order.
    // clang-format off
    const GraphOptStepArray _graphOptimisationSteps =
    {{
        {
            {
#if LOG_TRACE1_ON
                &GraphOptimiser::VisitTensorLog
#endif
            },
            {
#if LOG_TRACE1_ON
                &GraphOptimiser::VisitOperatorLog,
#endif
            }
        },
        {
            {},
            {
                // pattern-matching functions
                // (must run before supported-operator checks)
                // Every pattern-matching function is responsible of calling
                // _supportedOperators->Check(newOp)
                // before replacing a pattern with newOp
                &TFLiteGraphOptimiser::RewriteSpaceToBatchConvBatchToSpace,
                &TFLiteGraphOptimiser::LowerVariables,
                &TFLiteGraphOptimiser::RewriteDequantizeSqrtQuantize,
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::SupportedOperatorChecks,
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::ClampActivations,
                &TFLiteGraphOptimiser::FixupBias,
                &TFLiteGraphOptimiser::ConvertConvolutionGroup,
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::RewriteSlice,
                &TFLiteGraphOptimiser::RewriteStridedSlice,
                &TFLiteGraphOptimiser::RewritePack,
                &TFLiteGraphOptimiser::RewriteUnpack
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::RewriteBatchMatMul,
                &TFLiteGraphOptimiser::RewriteFullyConnectDynamic
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::ConvertTranspose,
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::FixupDilationGT2,
                &TFLiteGraphOptimiser::ConvertReduceMinMaxAnyAll,
                &TFLiteGraphOptimiser::ConvertGeluToLUT,
                &TFLiteGraphOptimiser::ConvertEluToLUT,
                &TFLiteGraphOptimiser::ConvertExpToLUT,
                &TFLiteGraphOptimiser::ConvertLogToLUT,
                &TFLiteGraphOptimiser::ConvertTanhSigmoidToLUT,
                &TFLiteGraphOptimiser::ConvertSoftmaxOps,
                &TFLiteGraphOptimiser::ConvertLstmOps,
                &TFLiteGraphOptimiser::ConvertMeanOps,
                &TFLiteGraphOptimiser::ConvertPrelu,
                &TFLiteGraphOptimiser::ConvertLeakyRelu,
                &TFLiteGraphOptimiser::ConvertHardSwishToLUT,
                &TFLiteGraphOptimiser::ConvertRSqrtToLUT,
                &TFLiteGraphOptimiser::ConvertSqrtToLUT,
                &TFLiteGraphOptimiser::MergeDequantizeLUTQuantize,
                &TFLiteGraphOptimiser::ConvertReverse,
                &TFLiteGraphOptimiser::ConvertGather,
                &TFLiteGraphOptimiser::RewriteSquaredDifference,
                &TFLiteGraphOptimiser::ConvertScatter,
                &TFLiteGraphOptimiser::ConvertResize,
                &TFLiteGraphOptimiser::ConvertMirrorPad,
                &TFLiteGraphOptimiser::ConvertPadV2,
                &TFLiteGraphOptimiser::ConvertLess,
                &TFLiteGraphOptimiser::RewriteTransposeConvPadding,
                &TFLiteGraphOptimiser::RewriteConcat,
            }
        },
        {
            {},
            {
                &TFLiteGraphOptimiser::ConvertZeroPoint,
                &TFLiteGraphOptimiser::LegalizeAsymmetricQuantization,
                &TFLiteGraphOptimiser::ConvertQuantizationToExplicit,
            }
        },
        {
            {
#if LOG_TRACE1_ON
                &GraphOptimiser::VisitTensorLog
#endif
            },
            {
#if LOG_TRACE1_ON
                &GraphOptimiser::VisitOperatorLog,
#endif
                &GraphOptimiser::RecordOptimisation
            }
        }
    }};
    // clang-format on

    explicit TFLiteGraphOptimiser(IArchitectureConstraints *constraints,
        std::unique_ptr<TfLiteSupportedOperators> supportedOps, const GraphOptimiserOptions &options, OptimiserDatabase *db);

    const GraphOptStepArray &GraphOptimisationSteps() const { return _graphOptimisationSteps; }

    void OptimiseGraph(Graph *graph);
};

}  // namespace regor
