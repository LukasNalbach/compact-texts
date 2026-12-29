# compact-texts

This repository contains C++20 classes that store a text. They give random access to the symbols of the text and compare
substrings quickly. Two of the classes store the text with fewer bits per symbol.

- `direct_text` works on the array of the caller, with one byte or one integer of 1 to 8 bytes per symbol.
- `packed_text` stores ceil(log2 sigma) bits per symbol, where sigma is the alphabet size. The symbols are bytes or
  32-bit integers.
- `split_text` stores fewer bits for frequent symbols. The symbols are bytes or 32-bit integers.

The classes are header-only and in the namespace `compact_texts`. `packed_text` and `split_text` are built in parallel
with OpenMP.

All classes have these functions:

- `text[i]` and `char_at(i)` return a symbol, and `cursor_at(i)` reads the symbols from position `i` on.
- `lce(i, j)` and `lce_left(i, j)` return the length of the longest common extension from the positions `i` and `j` to
  the right and to the left.
- `equal(i, j, len)` compares two substrings, and `hash(i, len)` returns a hash value of a substring.
- `size()`, `sigma()` and `size_in_bytes()` return the length of the text, the alphabet size and the memory usage.

## Contents

- [Build](#build)
- [C++ usage](#c-usage)
- [Tests](#tests)
- [License](#license)

## Build

Requirements: a C++20 compiler, CMake 3.21 or later and OpenMP.

```shell
git clone https://github.com/LukasNalbach/compact-texts.git
cd compact-texts
cmake -B build -G Ninja
cmake --build build
```

`cmake` downloads the submodule [string-utils](https://github.com/LukasNalbach/string-utils), which provides the build
settings and helpers. The test is written to `build/tests/`. It is built if `COMPACT_TEXTS_BUILD_TESTS` is switched on
(default: `ON` if compact-texts is the top-level project).

The [README of string-utils](https://github.com/LukasNalbach/string-utils#options-and-environment-variables) describes
further options and environment variables, which start with `COMPACT_TEXTS`. With `COMPACT_TEXTS_MARCH_NATIVE` (default:
`ON`), `split_text` uses AVX2 or AVX-512 VBMI if the CPU supports them.

### macOS

Apple Clang does not include an OpenMP runtime. Install LLVM's `libomp` and the build tools with
[Homebrew](https://brew.sh):

```shell
brew install cmake ninja libomp
```

The compiler is part of Xcode and of the Command Line Tools, which `xcode-select --install` installs. Version 26 or
later is required.

Then build as described above. CMake finds `libomp` if it was installed with Homebrew or MacPorts. For any other
installation, pass its directory with `-DOpenMP_ROOT=<prefix>`. The README of
[string-utils](https://github.com/LukasNalbach/string-utils#macos) describes the differences from Linux. The build was
tested on Apple silicon with Apple Clang 21 (macOS 26).

## C++ usage

Add compact-texts to a CMake project and link the target `compact_texts`:

```cmake
add_subdirectory(external/compact-texts EXCLUDE_FROM_ALL)
target_link_libraries(<target> PRIVATE compact_texts)
```

If the project uses string-utils itself, it has to add string-utils before compact-texts. Then compact-texts uses this
copy.

```cpp
#include <iostream>
#include <string>

#include <compact_texts/direct_text.hpp>
#include <compact_texts/packed_text.hpp>
#include <compact_texts/split_text.hpp>

int main() {
    std::string input = "abracadabra abracadabra";
    const uint64_t n = input.size();

    compact_texts::direct_text<char> direct(input.data(), n);
    compact_texts::packed_text<> packed(input.data(), n);
    compact_texts::split_text<> split(input.data(), n);

    std::cout << "sigma: " << packed.sigma() << ", bits per symbol: "
              << int(packed.width()) << std::endl; // 6, 3
    std::cout << packed.char_at(4) << split.char_at(5) << std::endl; // ca

    // longest common extension of the suffixes at 0 and 12
    std::cout << direct.lce(0, 12) << " " << packed.lce(0, 12) << " "
              << split.lce(0, 12) << std::endl; // 11 11 11

    // longest common extension of the prefixes ending at 10 and 22
    std::cout << split.lce_left(10, 22) << std::endl; // 11

    std::cout << std::boolalpha << packed.equal(0, 7, 4) << std::endl; // true

    auto cursor = split.cursor_at(1);
    for (int k = 0; k < 3; k++) std::cout << split.to_char(cursor.next());
    std::cout << std::endl; // bra
}
```

## Tests

```shell
build/tests/test-compact-texts
```

The test checks the classes with random inputs. These environment variables control it:

- `COMPACT_TEXTS_TEST_SECONDS`: the maximum time per function in seconds (default: 10)
- `COMPACT_TEXTS_TEST_ITERATIONS`: the maximum number of inputs per function (default: 1000)
- `COMPACT_TEXTS_TEST_SEED`: the seed of the inputs. If the test fails, it prints its seed; run the test with this seed
  to repeat its inputs.

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE). string-utils and the libraries in its
`external/` have their own licenses.
