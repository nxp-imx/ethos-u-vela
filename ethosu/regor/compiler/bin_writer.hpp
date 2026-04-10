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

#pragma once

#include "architecture/address.hpp"
#include "architecture/architecture.hpp"
#include "compiler/graph.hpp"
#include "compiler/tensor.hpp"

#include <memory>
#include <unordered_map>
#include <vector>

namespace regor
{

// Bin format header structure
struct BinHeader
{
    char magic[4];           // "BIN1"
    uint32_t version;        // Format version = 1
    uint32_t cms_offset;     // Offset to command stream data
    uint32_t cms_size;       // Size of command stream data
    uint32_t weights_offset; // Offset to weights data
    uint32_t weights_size;   // Size of weights data
    uint32_t tensor_offsets_offset; // Offset to tensor offsets array
    uint32_t tensor_offsets_size;   // Size of tensor offsets array (bytes)
    uint32_t num_tensors;    // Number of tensors
    uint32_t arena_size;     // Required arena size
    uint32_t reserved[6];    // Reserved for future use
};

class BinWriter
{
public:
    // Serialize to a single binary buffer containing CMS, weights, and tensor offsets
    std::pair<std::unique_ptr<const uint8_t[]>, size_t> Serialise(
        const std::vector<std::unique_ptr<Graph>> &graphs,
        const std::vector<TensorAddressMap> &tensor_address_maps);

private:
    // Get command stream and weights tensors from CustomNpuOp
    const Tensor *GetCommandStreamTensor(const Operation *customNpuOp);
    const Tensor *GetWeightsTensor(const Operation *customNpuOp);

    // Build tensor offsets array sorted by tensor index
    std::vector<int32_t> BuildTensorOffsets(
        const Graph *graph,
        const TensorAddressMap &tensor_address_map);
};

}  // namespace regor
