# pixtreme-infer-spanv2

## Purpose

`pixtreme-infer-spanv2` provides the SPANv2 (Swift Parameter-free Attention
Network V2) architecture module for `pixtreme.infer`. It reads SPANv2
safetensors weights and derives the scale (x1, x2 or x4), feature channels and
block count from the file. The import package is `pixtreme.infer.spanv2`.

The module builds TensorRT networks in C++ and uses tensoracle to build,
cache and open engines through core's model lifecycle and named API. It supports ordinary inference and CUDA Graph replay.
Weights and engines are not distributed with the package.

## Supported environment

- Linux x86_64 with glibc 2.28 or newer
- Native Windows x86_64
- Python 3.12 or newer
- NVIDIA GPU: sm86, sm89 or sm120
- CUDA 13 with a compatible NVIDIA driver, TensorRT 11.2 or newer and CuPy for CUDA 13

Release wheels embed the native SPANv2 plugin and cubins for all three GPU
targets in the model library. Installation needs no C++ compiler or CUDA/TensorRT SDK setup.

## Installation

Install from PyPI:

```sh
python -m pip install pixtreme-infer-spanv2
```

The package depends on `pixtreme>=3.12.0`, `pixtreme-infer>=0.37.0` and `tensoracle>=3.10.0`.
Install TensorRT 11.2 or newer (major version 11) from
[NVIDIA's apt repository](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-debian.html)
on the host:

```sh
sudo apt-get install libnvinfer11
```

Package initialization imports `tensoracle.tensorrt` before native code. That
import loads the host's `libnvinfer.so.11` using the loader's normal search,
or an installed pip TensorRT runtime (`tensorrt_libs`) if the host runtime is unavailable.
Only one runtime is loaded. On Windows, tensoracle loads `nvinfer_11.dll` and the
builder resource DLLs from the selected runtime's directory. SPANv2 retains its
own `bin` DLL directory registration without changing `PATH`. See tensoracle's
[TensorRT runtime API](https://sync-dev-org.github.io/tensoracle/docs/api/runtime/).
For a pip installation, use tensoracle's TensorRT extra:

```sh
python -m pip install 'tensoracle[tensorrt]'
```

This package declares no TensorRT runtime dependency or extra. Use CuPy matching the application's CUDA environment,
such as `cupy-cuda13x` for CUDA 13.

Wheels and `SHA256SUMS` are also available from the
[GitHub Releases](https://github.com/sync-dev-org/pixtreme-infer-spanv2/releases).
Download the wheel for your platform and the same version's `SHA256SUMS` into
one directory. `SHA256SUMS` covers the assets for both platforms, and
`--ignore-missing` limits the check to the files you downloaded. In that directory,
verify the checksum and install the wheel:

```sh
sha256sum --check --ignore-missing SHA256SUMS
python -m pip install ./pixtreme_infer_spanv2-*.whl
```

On Windows, compare the hash from PowerShell with the wheel's line in
`SHA256SUMS`, ignoring letter case, then install the wheel by its full file name:

```powershell
Get-FileHash .\<wheel file name> -Algorithm SHA256
python -m pip install .\<wheel file name>
```

## Weights

Supply the training export directory containing `weights.safetensors` and
`manifest.json`. Pass this directory as `weights`; a file path is rejected.
`weights.safetensors` contains one set of float32 tensors with the
SPANv2 network's unprefixed `state_dict` keys. Its header must
include the following metadata. All metadata values are strings:

| Key | Value |
|---|---|
| `spanv2.format` | `"1"` |
| `spanv2.upscale` | `"1"`, `"2"` or `"4"` |
| `spanv2.feature_channels` | Feature channel count C, as a positive decimal integer string |
| `spanv2.num_blocks` | Block count B, as a positive decimal integer string |
| `spanv2.bias` | `"true"` or `"false"` |
| `spanv2.io` | `"rgb-0-1"` |
| `spanv2.color` | `"srgb"` |

Tensor names, shapes and dtypes must agree with the declared architecture.
Missing metadata, unsupported values or inconsistent tensors are rejected
before engine creation with their observed and accepted values. PyTorch
checkpoint files (pickle) are not accepted; the exporter must produce this
safetensors format. The inference runtime does not require PyTorch.

The manifest must have `kind: "inference_weights"`, a `source` object and
`metadata` with `scale`, `input_color`, `output_color`, `normalization` and
`value_clipping`. Each color has `colorspace` and `gamma`. The manifest's
integer `scale` must equal `spanv2.upscale`. Both colors must use `sRGB` or
`Rec.709` colorspace with `sRGB` gamma, matching the header's `srgb` meaning.
Conflicts report the field and both declarations before engine creation.
Provenance in `source`, unknown metadata fields, `normalization` and
`value_clipping` are not compared with the header.

To migrate from a single safetensors file, obtain its complete training export
from the producer and replace the `weights` setting with that directory's path.

## Public API

Import `pixtreme.infer.spanv2` to initialize its dependencies. Creation and
queries use core's common Python API with the architecture name `"spanv2"`:

```python
import pixtreme.infer.spanv2
from pixtreme.infer import create_model, query_family, query_option_definitions

options = {
    "weights": "/path/to/training-export",
    "precision": "fp16",
    "input_height": "540",
    "input_width": "960",
}
model = create_model("spanv2", options)
family = query_family("spanv2")
definitions = query_option_definitions("spanv2")
```

Settings are strings. `weights`, `precision`, `input_height` and `input_width`
are required for creation. `use_cuda_graph` is optional and defaults to
`"false"`; pass `"true"` to enable it. `query_option_definitions("spanv2")` returns
each setting's type, bounds or accepted values, and default. The SPANv2 package
provides dependency initialization and its DLL directory registration. Core
provides the model adapter and typed contract values.

Creation validates the settings, manifest and producer safetensors and publishes
`model.contract` without acquiring a CUDA context or GPU storage. The contract
contains the precision, input dimensions, artifact scale and graph choice.
`model.family_contract` declares exact RGB float32 Frames, sRGB colorspace and
gamma, no color matrix and no auxiliary parameters. Family and setting queries
read neither weights nor manifests and initialize no CUDA state. Family queries accept omitted
creation settings and validate every supplied setting.

Both input dimensions must be positive integers. Precision must be `"fp32"` or
`"fp16"`. FP32 uses standard TensorRT layers and serves as the comparison reference.
FP16 uses the embedded cubin plugin for the fused tail. Both precisions accept and
return float32 Frames.

The FP16 plugin addresses its tensors with 32-bit offsets, which limits the input's
height times width. The limit is 2147483647 divided by the larger of C rounded up to
a multiple of 8 and 3 times the squared scale, rounded down. With C = 128 at scale 1
it is 16777215 pixels: 4095x4096 is accepted and 4096x4096 is not. FP16 creation
rejects larger inputs and reports the two setting names and the limit.

`model.prepare(device=None, stream=None)` repeats artifact validation and acquires the
engine, execution and GPU storage. `device` takes a `px.core.Device` or a string such
as `"cuda:0"`; `stream` takes a pixtreme `Stream` or an object implementing
`__cuda_stream__`, such as a CuPy stream. Integers are rejected for both. An omitted
device follows the stream, or selects the first CUDA device without one; an omitted
stream selects the device's default stream. The prepared contract equals the
constructor's contract. A changed contract or failed preparation requires a new instance.
Entering `with model:` prepares a new ordinary instance with the default device
and stream; an explicitly prepared instance keeps its selected stream.
`model.close()` releases resources and is idempotent. Inference before preparation,
after failed preparation or after close raises `RuntimeError` before backend work.

The first preparation for a combination of weights and settings builds a TensorRT engine,
which takes minutes, and saves it in tensoracle's cache for later preparations. TensorRT
chooses kernels by timing them during the build, so other work on the same GPU can lead it
to a slower engine, and that engine is then reused. On an RTX A6000, engines for 128/6 x2
FP16 at 540x960 took 27.2-27.4 ms when built on an idle GPU and 27.6-31.3 ms when built
while the GPU ran other inference. Run the first preparation while the GPU is idle. To
replace an engine built on a busy GPU, close every model that uses it, delete the file that
`tensoracle cache list` shows for the weights and prepare again.

A saved engine is reused while the weights, settings, GPU and TensorRT version stay the
same. Another version of this package reuses your saved engines when it defines the same
network and, for FP16, embeds the same cubin plugin. Otherwise it builds the engines again
on their first preparation.

The input must be a `pixtreme.core.Frame` with contiguous CUDA pixels of shape
`(height, width, 3)`, dtype `float32`, `channels=("R", "G", "B")`,
`colorspace="sRGB"`, `gamma="sRGB"` and `matrix=None`. Pixels use the RGB 0–1
convention declared by `spanv2.io`. The module performs no range or color
conversion, subtracts no mean and does not clip output values. The output has
the same dtype and color metadata and shape `(height * scale, width * scale, 3)`.

```python
import cupy as cp
import pixtreme as px
import pixtreme.infer.spanv2
from pixtreme.infer import create_model

input_hw = (540, 960)
model = create_model("spanv2", {
    "weights": "/path/to/training-export", "precision": "fp16",
    "input_height": str(input_hw[0]), "input_width": str(input_hw[1]),
})
contract = model.contract  # CPU-only inspection
stream = px.cuda.stream_create(device="cuda:0", non_blocking=True)
model.prepare(device="cuda:0", stream=stream)

with cp.cuda.Stream.from_external(stream), model:
    # Replace this black image with your contiguous RGB float32 CUDA pixels.
    pixels = cp.zeros((*input_hw, 3), dtype=cp.float32)
    input_frame = px.core.Frame(
        data=pixels, channels=("R", "G", "B"), colorspace="sRGB",
        gamma="sRGB", matrix=None, stream=stream,
    )
    output_frame = model(input_frame, stream=stream)
    stream.synchronize()
    output_pixels = cp.from_dlpack(output_frame)
```

Reuse one instance for sequential requests on its prepared device and stream.
Ordinary execution passes the native Frame's input address directly to TensorRT
and allocates an independent output Frame. All pixel work stays on the GPU.
Borrowed input allocations must remain alive until their queued uses finish.
Complete pending stream work before closing the model.

For CUDA Graph inference, set `"use_cuda_graph": "true"` in the creation settings.
Prepare the model with an explicit non-default stream and pass that stream to every
call. Core warms up and captures the module's single route during preparation
without consuming requests. Each call copies the current
input into fixed GPU storage, replays the graph and copies its result into an
independent output Frame. Later requests and model cleanup do not change earlier
outputs. A different configuration, device or stream requires a new instance.

Output pixels are allocated on the inference stream. Pixtreme's native output
allocations retain a pixtreme `Stream`, as above, and the owner of a stream passed as
a `__cuda_stream__` object. C and C++ callers that borrow a native stream pass its
owner, a `pixtreme_cuda_owner_t` with `retain` and `release` callbacks, to
`pixtreme_cuda_stream_borrow` or `pixtreme::cuda::stream_borrow`; each output then
keeps the stream alive. Pixtreme cannot allocate an output on a
non-default stream borrowed without an owner, so inference on such a stream fails.
`clone()` always copies pixels into an independent allocation. To read on another
stream, use the Frame's `wait` and `record_stream` methods or the DLPack stream
handoff.

## C and C++

The wheel includes `include/pixtreme/infer/spanv2.h`, the components library
`lib/libpixtreme_infer_spanv2.so.2`, its shared entry library and a CMake package
under `pixtreme/infer/spanv2/`. The public header declares the builtin
components entry; model creation and queries use core's C or C++ API. Programs
use the same native implementation and embedded plugin as Python without
loading an interpreter. The module's SONAME major is 2; Windows uses
`pixtreme_infer_spanv2-2.dll`. Native consumers use core's C ABI 4.2
(`libpixtreme_infer.so.4`, core 0.37.0 or newer) and pixtreme 3.12.0 or newer
(`libpixtreme.so.3`).

Core's name factory creates this module without linking its library
directly. The wheel installs `lib/libpixtreme_infer_spanv2_entry.so` beside
the model library. C callers use `pixtreme_infer_model_create_by_name` with
the name `"spanv2"`; C++ callers can use:

```cpp
#include <pixtreme/infer/core.hpp>

auto model = pixtreme::infer::Model::create_by_name("spanv2", {
    {"weights", "/path/to/training-export"}, {"precision", "fp16"},
    {"input_height", "540"}, {"input_width", "960"},
    {"use_cuda_graph", "false"},
});
```

`weights`, `precision`, `input_height` and `input_width` are required.
Only `use_cuda_graph` is optional; it accepts `"true"` or `"false"` and
defaults to `"false"`. Dimensions are positive native integers and precision
is `"fp32"` or `"fp16"`. Unknown, duplicate, missing and invalid settings
are rejected by key name without including submitted values in diagnostics.
The resulting handle uses the same core lifecycle for both entry routes.

Core also exposes the five setting definitions without creating a model,
reading weights or initializing CUDA. C callers use
`pixtreme_infer_option_definitions_query_by_name("spanv2", ...)`; C++ callers use
`pixtreme::infer::OptionDefinitions::query_by_name("spanv2")`, and Python callers
use `pixtreme.infer.query_option_definitions("spanv2")`. Each definition gives
the setting's type, bounds or accepted values, and default.
The factory validates these rules from the same declaration and separately
checks the checkpoint and addressable storage.

Applications that link the module library can select its builtin entry before
any named creation or query. Call `pixtreme_infer_module_entries_set` once per
process with the complete list of linked module entries. C++ callers can use
`pixtreme::infer::set_module_entries({pixtreme_infer_module_entry_spanv2()})`.
The entry descriptor has static storage and the name `spanv2`; both entry routes
return the same descriptor.

Core's `pixtreme_infer_family_query_by_name` queries the module without creating
a model, reading weights or initializing CUDA. Every creation setting is optional
for SPANv2 queries, because its family is constant: RGB channels, float32, sRGB
colorspace and sRGB gamma, without a color matrix. Supplied settings still reject
unknown and duplicate keys and invalid values by key name. The returned family
is independently owned and must be destroyed with `pixtreme_infer_family_destroy`.
For example, this C program selects the linked module and queries with no settings:

```c
#include <pixtreme/infer/spanv2.h>
#include <stdio.h>

int main(void) {
    const pixtreme_infer_module_entry_t *entries[] = {pixtreme_infer_module_entry_spanv2()};
    pixtreme_infer_error_t *error = NULL;
    pixtreme_infer_family_t *family = NULL;
    pixtreme_infer_status_t status = pixtreme_infer_module_entries_set(entries, 1, &error);
    if (status == PIXTREME_INFER_SUCCESS)
        status = pixtreme_infer_family_query_by_name("spanv2", NULL, 0, &family, &error);
    if (status != PIXTREME_INFER_SUCCESS)
        fprintf(stderr, "%s\n", pixtreme_infer_error_message(error));
    /* pixtreme_infer_family_get_desc borrows the declaration until destruction. */
    pixtreme_infer_family_destroy(family);
    pixtreme_infer_error_destroy(error);
    return status == PIXTREME_INFER_SUCCESS ? 0 : 1;
}
```

Omit entry-list setup to use the installed shared entry library. C++ callers
query with `pixtreme::infer::Family::query_by_name("spanv2", {})`; the returned
wrapper owns the family. A successful query does not promise that model creation
or preparation with the same settings will succeed.

Set `CMAKE_PREFIX_PATH` to the installed module directory, for example
`/path/to/site-packages/pixtreme/infer/spanv2`, and link the exported target:

```cmake
cmake_minimum_required(VERSION 3.26)
project(spanv2_example LANGUAGES C CXX)
find_package(pixtreme_infer_spanv2 2 CONFIG REQUIRED)
add_executable(example example.cpp)
target_link_libraries(example PRIVATE pixtreme_infer_spanv2::pixtreme_infer_spanv2)
```

The CMake package finds the companion core package in the same installation.
The public header uses core's descriptor contract. This C program creates a
core model handle through the named API:

```c
#include <pixtreme/infer/spanv2.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    pixtreme_infer_option_t weights = PIXTREME_INFER_OPTION_INIT;
    pixtreme_infer_option_t precision = PIXTREME_INFER_OPTION_INIT;
    pixtreme_infer_option_t height = PIXTREME_INFER_OPTION_INIT;
    pixtreme_infer_option_t width = PIXTREME_INFER_OPTION_INIT;
    weights.name = "weights"; weights.value = argv[1];
    precision.name = "precision"; precision.value = "fp16";
    height.name = "input_height"; height.value = "540";
    width.name = "input_width"; width.value = "960";
    const pixtreme_infer_option_t *options[] = {&weights, &precision, &height, &width};
    pixtreme_infer_model_t *model = NULL;
    pixtreme_infer_error_t *error = NULL;
    pixtreme_infer_status_t status = pixtreme_infer_model_create_by_name("spanv2", options, 4, &model, &error);
    if (status != PIXTREME_INFER_SUCCESS) {
        fprintf(stderr, "%s\n", pixtreme_infer_error_message(error));
        pixtreme_infer_error_destroy(error);
        return 1;
    }
    /* CPU-only construction has validated the weights and fixed contract.
       Use pixtreme_infer_model_prepare / run with pixtreme CUDA Frame handles. */
    status = pixtreme_infer_model_close(model, &error);
    pixtreme_infer_model_destroy(model);
    pixtreme_infer_error_destroy(error);
    return status == PIXTREME_INFER_SUCCESS ? 0 : 1;
}
```

Construction validates settings and weights before creating a CUDA context or
an engine. Preparation, inference, close and destruction use
`pixtreme_infer_model_*` from `pixtreme/infer/core.h`. C++ callers use core's
`pixtreme::infer::Model::create_by_name` as shown above.

Keep the module library loaded until every model handle has been destroyed.
Complete submitted GPU work before closing or destroying a model, as required
by the core lifecycle.

### Conan consumers

The shared recipe in `sync-dev-org/conan-recipes` supports both prebuilt
shared SDKs and source builds. Use the registered module version in your
consumer's `conanfile.txt`, selecting a release with C ABI major 2, and generate
both dependency files and the toolchain:

```ini
[requires]
pixtreme-infer-spanv2/<version>

[generators]
CMakeDeps
CMakeToolchain
```

Configure CMake with the generated `conan_toolchain.cmake`, then use
`find_package(pixtreme_infer_spanv2 2 CONFIG REQUIRED)` and link
`pixtreme_infer_spanv2::pixtreme_infer_spanv2`. Conan's generated config has
C ABI version `2.0`, with compatibility based on the major version; this is
independent of the module's distribution version. The recipe passes core,
pixtreme and tensoracle to the final link. TensorRT remains a host runtime.

When migrating an existing build directory from a recipe that used
`cmake_find_mode=none`, configure once with `cmake --fresh` and your usual
toolchain and build options. This clears the cached config inside the old
SDK. With the generated config selected, subsequent lock updates and Conan
installs can reuse the build directory without `--fresh`; CMake selects the
new package when you configure again. Wheel and module archive consumers
continue to use the installed CMake package described above.

## License

The project's own code is licensed under the MIT License. The full license
text is included in the source repository's `LICENSE` file and the wheel's
`.dist-info/licenses/LICENSE` file. The wheel also includes third-party
license texts and notices in its `.dist-info/licenses/` directory. The notice
for portions derived from the original SPANv2 code is included as
`licenses/SPANV2-LICENSE.txt` within that directory.

## Source builds

For source builds, the native CMake project resolves CUDA 13.2 headers, CRT
and the driver stub through Conan 2, using the repository's recipe, profiles
and lock. The Conan CLI version is pinned in `python/pyproject.toml`'s build
requirements. Conan obtains TensorRT's headers and link library from the shared
`tensorrt/11.2.1.2` recipe; the lock fixes its revision.
In the source repository, `python/tools/spanv2_cubin_plugin/README.md` describes
development checks, dependency preparation and wheel/sdist builds.

The public native library defaults to a shared library. Configure `cpp/` with
`-DBUILD_SHARED_LIBS=OFF` to build `libpixtreme_infer_spanv2.a` from source.
Both forms install the CMake target
`pixtreme_infer_spanv2::pixtreme_infer_spanv2`. The static archive contains only
SPANv2's objects; its CMake package passes core, pixtreme, tensoracle, TensorRT
and CUDA driver dependencies to the final link. It also propagates
`PIXTREME_INFER_SPANV2_STATIC` for the public header's declarations.
Static builds supply the builtin entry `pixtreme_infer_module_entry_spanv2`
and omit the shared entry library. A process must use one copy of the SPANv2
module. A binary that links the static library can contain no static cubin plugin with
a different bundle: tensoracle stops that link and names the conflict
`tensoracle_error_different_cubin_bundles_in_one_binary`. Put each such plugin in its own shared library. Wheels and prebuilt module archives contain shared libraries only.
Both forms embed the plugin and bundle and support FP32 and FP16 inference
without a separate plugin library, manifest or cubin directory.
The source repository's `cpp/README.md` gives the commands under "Static source builds".

## Development

The native and Python builds use ashiba 0.21.0 with the consumer recipe,
lock and `[tool.ashiba]` inputs in `python/pyproject.toml`. Conan supplies CMake and Ninja; the host needs Python, the pinned
Conan CLI, a C++ compiler and authenticated `gh` access for recipe preparation.
Run preparation before CMake, activate `conanbuild.sh`, then configure using
the generated CMake preset. In the source repository, `cpp/README.md` gives the
native build and test commands, and `python/tools/spanv2_cubin_plugin/README.md`
gives those for Python development and release. Python development uses a wheel
installation for this namespace package.
