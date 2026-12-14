/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfGroupIdHelper.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

namespace facebook::velox::cudf_velox {

CudfGroupIdHelper::CudfGroupIdHelper(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    RowTypePtr outputType,
    const core::PlanNodeId& planNodeId,
    const std::string& operatorName,
    std::optional<nvtx3::color> color,
    std::vector<std::vector<ProjectionColumn>> projections,
    size_t numInputColumns)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          std::move(outputType),
          planNodeId,
          operatorName,
          color,
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput |
              NvtxMethodFlag::kClose,
          std::nullopt,
          std::nullopt),
      projections_(std::move(projections)),
      numInputColumns_(numInputColumns) {
  VELOX_CHECK(!projections_.empty());

  // Walk the projections backwards so the first sighting of a channel is its
  // last use.
  moveInputColumns_.resize(projections_.size());
  std::vector<bool> seenChannels(numInputColumns_, false);
  for (auto projection = projections_.size(); projection-- > 0;) {
    const auto& columns = projections_[projection];
    VELOX_CHECK_EQ(columns.size(), outputType_->size());
    moveInputColumns_[projection].assign(columns.size(), false);
    for (auto column = columns.size(); column-- > 0;) {
      const auto channel = columns[column].channel;
      if (channel == kConstantChannel) {
        VELOX_CHECK(
            columns[column].makeScalar != nullptr,
            "Constant projection column has no scalar factory");
        continue;
      }
      VELOX_CHECK_LT(channel, numInputColumns_);
      if (!seenChannels[channel]) {
        seenChannels[channel] = true;
        moveInputColumns_[projection][column] = true;
      }
    }
  }
  for (column_index_t channel = 0; channel < numInputColumns_; ++channel) {
    if (!seenChannels[channel]) {
      unusedChannels_.push_back(channel);
    }
  }
}

bool CudfGroupIdHelper::needsInput() const {
  return !noMoreInput_ && !hasInput_;
}

bool CudfGroupIdHelper::isFinished() {
  return noMoreInput_ && !hasInput_;
}

void CudfGroupIdHelper::doAddInput(RowVectorPtr input) {
  VELOX_CHECK(!hasInput_, "Previous input not fully consumed");
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(
      cudfInput, "Expected CudfVector input: {}", operatorType());

  // Read before release(), which invalidates the vector.
  numRows_ = static_cast<cudf::size_type>(cudfInput->size());
  stream_ = cudfInput->stream();
  inputColumns_ = cudfInput->release()->release();
  VELOX_CHECK_EQ(inputColumns_.size(), numInputColumns_);
  // No projection reads these, so do not hold them until the last projection.
  for (const auto channel : unusedChannels_) {
    inputColumns_[channel].reset();
  }
  hasInput_ = true;
}

RowVectorPtr CudfGroupIdHelper::doGetOutput() {
  if (!hasInput_) {
    return nullptr;
  }

  const auto outputMr = get_output_mr();
  const auto& columns = projections_[projectionIndex_];
  const auto& moveInputColumns = moveInputColumns_[projectionIndex_];

  if (scalars_.empty()) {
    scalarStream_ = stream_;
    scalars_.reserve(projections_.size());
    for (const auto& projection : projections_) {
      auto& scalars = scalars_.emplace_back();
      scalars.reserve(projection.size());
      for (const auto& column : projection) {
        scalars.push_back(
            column.makeScalar ? column.makeScalar(stream_, pool()) : nullptr);
      }
    }
  }
  const auto& scalars = scalars_[projectionIndex_];

  std::vector<std::unique_ptr<cudf::column>> outputColumns;
  outputColumns.reserve(columns.size());
  // TODO: Avoid deep copies by letting the output reference the input columns,
  // copying only when a downstream operator needs to own them.
  for (size_t i = 0; i < columns.size(); ++i) {
    const auto channel = columns[i].channel;
    if (channel == kConstantChannel) {
      outputColumns.push_back(
          cudf::make_column_from_scalar(
              *scalars[i], numRows_, stream_, withTempMr(outputMr)));
    } else if (moveInputColumns[i]) {
      outputColumns.push_back(std::move(inputColumns_[channel]));
    } else {
      outputColumns.push_back(
          std::make_unique<cudf::column>(
              *inputColumns_[channel], stream_, withTempMr(outputMr)));
    }
  }

  recordScalarReads();

  if (++projectionIndex_ == projections_.size()) {
    projectionIndex_ = 0;
    inputColumns_.clear();
    hasInput_ = false;
  }

  auto outputTable = std::make_unique<cudf::table>(std::move(outputColumns));
  return std::make_shared<CudfVector>(
      pool(), outputType_, numRows_, std::move(outputTable), stream_);
}

void CudfGroupIdHelper::recordScalarReads() {
  // Same stream: the free is already ordered after the reads.
  if (stream_.get() == scalarStream_->get()) {
    return;
  }
  // 'scalars_' are allocated on 'scalarStream_', so their free is stream-
  // ordered there regardless of which batch's stream read them. Recording the
  // completion of this batch's reads and making 'scalarStream_' wait for it
  // keeps the free behind every read. See
  // CudfNestedLoopJoinProbe::recordReadCompletion().
  if (!cudaEvent_) {
    cudaEvent_ = std::make_unique<CudaEvent>();
  }
  cudaEvent_->recordFrom(stream_).waitOn(*scalarStream_);
}

void CudfGroupIdHelper::doClose() {
  Operator::close();
  inputColumns_.clear();
  // No explicit sync: every read already made 'scalarStream_' wait for it, and
  // the free of 'scalars_' is enqueued on 'scalarStream_'.
  scalars_.clear();
}

} // namespace facebook::velox::cudf_velox
