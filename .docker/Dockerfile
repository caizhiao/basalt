FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG LLVM_VERSION=21
ARG RUST_VERSION=1.93.1

ENV TZ=Etc/UTC
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV VCPKG_DEFAULT_TRIPLET=x64-linux
ENV PATH="/root/.cargo/bin:/usr/lib/llvm-${LLVM_VERSION}/bin:${PATH}"
ENV CC="clang-${LLVM_VERSION}"
ENV CXX="clang++-${LLVM_VERSION}"

SHELL ["/bin/bash", "-lc"]

RUN set -euxo pipefail \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      git \
      curl \
      wget \
      zip \
      unzip \
      tar \
      pkg-config \
      build-essential \
      ccache \
      python3-pip \
      gnupg \
      lsb-release \
      doxygen \
      graphviz \
      autoconf \
      autoconf-archive \
      automake \
      bison \
      libtool \
      libltdl-dev \
      ninja-build \
      openssh-client \
      python3-venv \
      libgl1-mesa-dev \
      libglu1-mesa-dev \
      libx11-dev \
      libxcursor-dev \
      libxinerama-dev \
      libxrandr-dev \
      libxi-dev \
      libxtst-dev \
      libftdi-dev \
      libusb-1.0-0-dev \
      libudev-dev \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | tee /etc/apt/trusted.gpg.d/apt.llvm.org.asc >/dev/null \
    && echo "deb http://apt.llvm.org/$(lsb_release -cs)/ llvm-toolchain-$(lsb_release -cs)-${LLVM_VERSION} main" > /etc/apt/sources.list.d/llvm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      "clang-${LLVM_VERSION}" \
      "libclang-rt-${LLVM_VERSION}-dev" \
      "lld-${LLVM_VERSION}" \
      "llvm-${LLVM_VERSION}" \
      "llvm-${LLVM_VERSION}-tools" \
      "clang-format-${LLVM_VERSION}" \
      "clang-tidy-${LLVM_VERSION}" \
    && update-alternatives --install /usr/bin/cc cc "/usr/bin/clang-${LLVM_VERSION}" 100 \
    && update-alternatives --install /usr/bin/c++ c++ "/usr/bin/clang++-${LLVM_VERSION}" 100 \
    && update-alternatives --set cc "/usr/bin/clang-${LLVM_VERSION}" \
    && update-alternatives --set c++ "/usr/bin/clang++-${LLVM_VERSION}" \
    && python3 -m pip install --no-cache-dir cmake pre-commit \
    && curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}" \
    && rustup component add rustfmt clippy \
    && command -v "clang-${LLVM_VERSION}" \
    && command -v cc \
    && command -v c++ \
    && command -v llvm-profdata \
    && command -v cargo \
    && rustc --version \
    && cargo --version \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN set -euxo pipefail \
    && apt-get update \
    && apt-get install -y --no-install-recommends sudo zsh \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=1000
# 创建与宿主机 UID/GID 对齐的普通开发用户
RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} \
        --gid ${USER_GID} \
        --create-home \
        --shell /bin/bash \
        ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" \
        > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace \
    && chown -R ${USERNAME}:${USERNAME} /workspace

# 安装 Oh My Zsh 及插件 (root)
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended \
    && git clone --depth=1 https://github.com/zsh-users/zsh-autosuggestions \
        ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions \
    && git clone --depth=1 https://github.com/zsh-users/zsh-syntax-highlighting.git \
        ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting \
    && sed -i \
        's/plugins=(git)/plugins=(git zsh-autosuggestions zsh-syntax-highlighting extract)/g' \
        ~/.zshrc

ENV TERM=xterm-256color
ENV COLORTERM=truecolor

RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get update \
    && apt-get install -y nodejs \
    && npm install -g @openai/codex \
    && rm -rf /var/lib/apt/lists/*

ARG OPENCV_VERSION=4.12.0
ARG EIGEN_VERSION=5.0.1
ARG SOPHUS_VERSION=1.24.6
ARG MAGIC_ENUM_VERSION=0.9.7
ARG OPENGV_COMMIT=91f4b19c73450833a40e463ad3648aae80b3a7f3
ARG BASALT_HEADERS_COMMIT=aa441ba3e51050c47ba1902537792a2e4db7e43d
ARG PALSIGSLOT_VERSION=1.2.3
ARG PANGOLIN_VERSION=0.9.4

RUN set -euxo pipefail \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      libglew-dev \
      libepoxy-dev \
      libglfw3-dev \
      libjpeg-dev \
      libpng-dev \
      libwebp-dev \
      zlib1g-dev \
      libavcodec-dev \
      libavformat-dev \
      libavutil-dev \
      libswscale-dev \
      libswresample-dev \
      libtbb-dev \
      libeigen3-dev \
      libfmt-dev \
      libcli11-dev \
      nlohmann-json3-dev \
      libgtest-dev \
      libcereal-dev \
      rapidjson-dev \
      libxkbcommon-dev \
    && perl -0pi -e 's#    GenericStringRef& operator=\(const GenericStringRef& rhs\) \{ s = rhs\.s; length = rhs\.length; \}#    GenericStringRef& operator=(const GenericStringRef&) = delete;#g' /usr/include/rapidjson/document.h \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/opencv/opencv.git \
    && git -C "${src}" fetch --depth=1 origin "${OPENCV_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DBUILD_LIST=core,imgproc,imgcodecs,videoio,calib3d,features2d,flann \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTS=OFF \
      -DBUILD_PERF_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_DOCS=OFF \
      -DBUILD_opencv_apps=OFF \
      -DBUILD_JAVA=OFF \
      -DBUILD_opencv_python2=OFF \
      -DBUILD_opencv_python3=OFF \
      -DBUILD_opencv_dnn=OFF \
      -DBUILD_opencv_gapi=OFF \
      -DBUILD_opencv_highgui=OFF \
      -DBUILD_opencv_world=OFF \
      -DWITH_FFMPEG=ON \
      -DWITH_JPEG=ON \
      -DWITH_PNG=ON \
      -DWITH_WEBP=ON \
      -DWITH_TBB=OFF \
      -DWITH_GTK=OFF \
      -DWITH_QT=OFF \
      -DWITH_OPENGL=OFF \
      -DWITH_IPP=OFF \
      -DWITH_OPENCL=OFF \
      -DWITH_1394=OFF \
      -DWITH_EIGEN=OFF \
      -DWITH_PROTOBUF=OFF \
      -DWITH_FLATBUFFERS=OFF \
      -DOPENCV_ENABLE_NONFREE=OFF \
      -DOPENCV_ENABLE_THREAD_SUPPORT=ON \
      -DOPENCV_GENERATE_PKGCONFIG=ON \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://gitlab.com/libeigen/eigen.git \
    && git -C "${src}" fetch --depth=1 origin "${EIGEN_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_TESTING=OFF \
      -DEIGEN_BUILD_BLAS=OFF \
      -DEIGEN_BUILD_BTL=OFF \
      -DEIGEN_BUILD_CMAKE_PACKAGE=ON \
      -DEIGEN_BUILD_DEMOS=OFF \
      -DEIGEN_BUILD_DOC=OFF \
      -DEIGEN_BUILD_LAPACK=OFF \
      -DEIGEN_BUILD_PKGCONFIG=ON \
      -DEIGEN_BUILD_SPBENCH=OFF \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/strasdat/Sophus.git \
    && git -C "${src}" fetch --depth=1 origin "${SOPHUS_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && perl -0pi -e 's/find_package\(Eigen3 3\.4\.0 REQUIRED\)/find_package(Eigen3 REQUIRED)/g' "${src}/CMakeLists.txt" \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_SOPHUS_TESTS=OFF \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/Neargye/magic_enum.git \
    && git -C "${src}" fetch --depth=1 origin "v${MAGIC_ENUM_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DMAGIC_ENUM_OPT_BUILD_EXAMPLES=OFF \
      -DMAGIC_ENUM_OPT_BUILD_TESTS=OFF \
      -DMAGIC_ENUM_OPT_INSTALL=ON \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/laurentkneip/opengv.git \
    && git -C "${src}" fetch --depth=1 origin "${OPENGV_COMMIT}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && perl -0pi -e 's/CXX_STANDARD 11/CXX_STANDARD 17/g; s/set\(CMAKE_BUILD_TYPE Release\)/if(NOT CMAKE_BUILD_TYPE)\n  set(CMAKE_BUILD_TYPE Release)\nendif()/g; s/add_definitions \(-march=native\)/add_definitions (-march=x86-64)/g; s/ENDIF\(\)\n\nset\(CMAKE_MODULE_PATH/ENDIF()\n\nadd_compile_options(-include cassert)\n\nset(CMAKE_MODULE_PATH/g' "${src}/CMakeLists.txt" \
    && grep -Fq -- '-march=x86-64' "${src}/CMakeLists.txt" \
    && ! grep -Fq -- '-march=native' "${src}/CMakeLists.txt" \
    && perl -0pi -e 's/ << samplingPoint\.transpose\(\)//g' "${src}/src/relative_pose/modules/main.cpp" \
    && printf '%s\n' \
      'find_package(Eigen3 CONFIG REQUIRED)' \
      'set(EIGEN_FOUND TRUE)' \
      'if(NOT EIGEN3_INCLUDE_DIR)' \
      '  get_target_property(_eigen3_inc Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)' \
      '  if(_eigen3_inc)' \
      '    list(GET _eigen3_inc 0 EIGEN3_INCLUDE_DIR)' \
      '  endif()' \
      'endif()' \
      'set(EIGEN_INCLUDE_DIR "${EIGEN3_INCLUDE_DIR}")' \
      'set(EIGEN_INCLUDE_DIRS "${EIGEN3_INCLUDE_DIR}")' \
      'set(EIGEN_VERSION "5.0.1")' \
      > "${src}/modules/FindEigen.cmake" \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_TESTS=OFF \
      -DBUILD_PYTHON=OFF \
      -DCMAKE_DEBUG_POSTFIX= \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_CXX_STANDARD=17 \
      -DCMAKE_CXX_STANDARD_REQUIRED=ON \
      -DCMAKE_CXX_FLAGS="-march=x86-64" \
    && grep -Fq -- "-march=x86-64" "${build}/build.ninja" \
    && ! grep -Fq -- '-march=native' "${build}/build.ninja" \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && llvm-objdump -d /usr/local/lib/libopengv.a > "${build}/opengv.disassembly" \
    && ! grep -Eq -- '%(ymm|zmm)[0-9]+' "${build}/opengv.disassembly" \
    && mkdir -p /usr/local/share/basalt \
    && printf 'opengv_commit=%s\neigen_version=%s\ncpu_target=%s\n' \
      "${OPENGV_COMMIT}" "${EIGEN_VERSION}" "x86-64" \
      > /usr/local/share/basalt/opengv-build-info.txt \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://gitlab.com/VladyslavUsenko/basalt-headers.git \
    && git -C "${src}" fetch --depth=1 origin "${BASALT_HEADERS_COMMIT}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_TESTING=OFF \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && for targets in \
      /usr/local/lib/cmake/basalt-headers/basalt-headers-targets.cmake \
      /usr/local/share/basalt-headers/basalt-headers-targets.cmake; do \
        if [ -f "${targets}" ]; then \
          perl -0pi -e 's#\$\{_IMPORT_PREFIX\}/include;\$\{_IMPORT_PREFIX\}/include#/usr/local/include#g; s#\$\{_IMPORT_PREFIX\}/include#/usr/local/include#g; s#INTERFACE_INCLUDE_DIRECTORIES "/include"#INTERFACE_INCLUDE_DIRECTORIES "/usr/local/include"#g; s#;/include(?=")##g; s#"/include;#"/usr/local/include;#g' "${targets}"; \
        fi; \
      done \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/palacaze/sigslot.git \
    && git -C "${src}" fetch --depth=1 origin "v${PALSIGSLOT_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DSIGSLOT_COMPILE_EXAMPLES=OFF \
      -DSIGSLOT_COMPILE_TESTS=OFF \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && src="$(mktemp -d)" \
    && build="$(mktemp -d)" \
    && git init "${src}" \
    && git -C "${src}" remote add origin https://github.com/stevenlovegrove/Pangolin.git \
    && git -C "${src}" fetch --depth=1 origin "v${PANGOLIN_VERSION}" \
    && git -C "${src}" checkout --detach FETCH_HEAD \
    && perl -0pi -e 's/add_compile_options\(-Wno-null-pointer-subtraction\)/add_compile_options(-Wno-null-pointer-subtraction)\n    add_compile_options(-Wno-error=missing-braces)/g' "${src}/CMakeLists.txt" \
    && cmake -S "${src}" -B "${build}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTS=OFF \
      -DBUILD_TOOLS=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_PANGOLIN_PYTHON=OFF \
      -DBUILD_PANGOLIN_FFMPEG=OFF \
      -DBUILD_PANGOLIN_LIBREALSENSE=OFF \
      -DBUILD_PANGOLIN_LIBREALSENSE2=OFF \
      -DBUILD_PANGOLIN_REALSENSE=OFF \
      -DBUILD_PANGOLIN_REALSENSE2=OFF \
      -DBUILD_PANGOLIN_OPENNI=OFF \
      -DBUILD_PANGOLIN_OPENNI2=OFF \
      -DBUILD_PANGOLIN_PLEORA=OFF \
      -DBUILD_PANGOLIN_TELICAM=OFF \
      -DBUILD_PANGOLIN_DEPTHSENSE=OFF \
      -DBUILD_PANGOLIN_UVC_MEDIAFOUNDATION=OFF \
      -DBUILD_PANGOLIN_V4L=OFF \
      -DBUILD_PANGOLIN_LIBDC1394=OFF \
      -DBUILD_PANGOLIN_LIBRAW=OFF \
      -DBUILD_PANGOLIN_LIBOPENEXR=OFF \
      -DBUILD_PANGOLIN_LIBPNG=ON \
      -DBUILD_PANGOLIN_LIBJPEG=ON \
    && cmake --build "${build}" -j"$(nproc)" \
    && cmake --install "${build}" \
    && rm -rf "${src}" "${build}"

RUN set -euxo pipefail \
    && find /usr/local/lib/cmake /usr/local/share -type f \( \
      -name '*Targets.cmake' -o \
      -name '*targets.cmake' -o \
      -name '*Config.cmake' -o \
      -name '*config.cmake' \
    \) -exec perl -0pi -e 's#\$\{_IMPORT_PREFIX\}/include#/usr/local/include#g; s#/usr/local/include;/usr/local/include(?=[;"\n])#/usr/local/include#g; s#INTERFACE_INCLUDE_DIRECTORIES "/include"#INTERFACE_INCLUDE_DIRECTORIES "/usr/local/include"#g; s#"/include;#"/usr/local/include;#g; s#;/include(?=[;"\n])##g' {} + \
    && ldconfig

RUN set -euxo pipefail \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      libspdlog-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN pip install scipy py-ubjson matplotlib --no-cache-dir

RUN npm install -g @openai/codex

USER ${USERNAME}

ENV HOME=/home/${USERNAME}

WORKDIR /workspace

# 安装 Oh My Zsh 及插件 (user)
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended \
    && git clone --depth=1 https://github.com/zsh-users/zsh-autosuggestions \
        ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions \
    && git clone --depth=1 https://github.com/zsh-users/zsh-syntax-highlighting.git \
        ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting \
    && sed -i \
        's/plugins=(git)/plugins=(git zsh-autosuggestions zsh-syntax-highlighting extract)/g' \
        ~/.zshrc

CMD ["zsh"]
