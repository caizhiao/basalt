/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <basalt/io/dataset_io.h>
#include <basalt/io/dataset_io_x3.h>

#ifndef BASALT_X3_ONLY
#include <basalt/io/dataset_io_euroc.h>
#include <basalt/io/dataset_io_kitti.h>
#include <basalt/io/dataset_io_rosbag.h>
#include <basalt/io/dataset_io_uzh.h>
#endif

namespace basalt {

DatasetIoInterfacePtr DatasetIoFactory::getDatasetIo(
    const std::string& dataset_type, bool load_mocap_as_gt) {
#ifdef BASALT_X3_ONLY
  UNUSED(load_mocap_as_gt);
  if (dataset_type == "x3_jpeg") {
    return DatasetIoInterfacePtr(new X3JpegIO);
  }
  if (dataset_type == "x3_mcap") {
    return DatasetIoInterfacePtr(new X3McapIO);
  }
  if (dataset_type == "x3") {
    std::cerr << "Dataset type x3 is not built into the X3-only VIO target; "
                 "export .insv files with basalt_x3_export and run with "
                 "--dataset-type x3_jpeg, or use --dataset-type x3_mcap for MCAP inputs."
              << std::endl;
  } else {
    std::cerr << "Dataset type " << dataset_type
              << " is not supported by the X3-only build" << std::endl;
  }
  std::abort();
#else
  if (dataset_type == "euroc") {
    return DatasetIoInterfacePtr(new EurocIO(load_mocap_as_gt));
  } else if (dataset_type == "bag") {
    return DatasetIoInterfacePtr(new RosbagIO);
  } else if (dataset_type == "uzh") {
    return DatasetIoInterfacePtr(new UzhIO);
  } else if (dataset_type == "kitti") {
    return DatasetIoInterfacePtr(new KittiIO);
  } else if (dataset_type == "x3") {
    return DatasetIoInterfacePtr(new X3IO);
  } else if (dataset_type == "x3_jpeg") {
    return DatasetIoInterfacePtr(new X3JpegIO);
  } else if (dataset_type == "x3_mcap") {
    return DatasetIoInterfacePtr(new X3McapIO);
  } else {
    std::cerr << "Dataset type " << dataset_type << " is not supported"
              << std::endl;
    std::abort();
  }
#endif
}

}  // namespace basalt
