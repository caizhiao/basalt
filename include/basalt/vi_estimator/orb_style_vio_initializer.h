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

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#pragma once

#include <algorithm>
#include <string>

#include <basalt/utils/vio_config.h>

namespace basalt {

struct OrbStyleVioInitializerOptions {
  bool enabled = false;
  double min_time_s = 2.0;
  int min_keyframes = 10;
  int min_matches = 100;
  double min_parallax_deg = 1.0;
  double max_reproj_error_px = 4.0;
  int visual_ba_iterations = 20;
  int inertial_iterations = 50;
  int full_ba_iterations = 20;

  static OrbStyleVioInitializerOptions fromConfig(const VioConfig& config) {
    OrbStyleVioInitializerOptions opts;
    opts.enabled =
        config.vio_init_algorithm == "orb_style_mono_inertial" &&
        config.optical_flow_rig_mode == "no_overlap_multicam" &&
        config.vio_init_metric_initializer;
    opts.min_time_s =
        std::max(0.0, config.vio_init_orb_min_time_s);
    opts.min_keyframes =
        std::max(2, config.vio_init_orb_min_keyframes);
    opts.min_matches =
        std::max(8, config.vio_init_orb_min_matches);
    opts.min_parallax_deg =
        std::max(0.0, config.vio_init_orb_min_parallax_deg);
    opts.max_reproj_error_px =
        std::max(0.1, config.vio_init_orb_max_reproj_error_px);
    opts.visual_ba_iterations =
        std::max(0, config.vio_init_orb_visual_ba_iterations);
    opts.inertial_iterations =
        std::max(0, config.vio_init_orb_inertial_iterations);
    opts.full_ba_iterations =
        std::max(0, config.vio_init_orb_full_ba_iterations);
    return opts;
  }
};

}  // namespace basalt
