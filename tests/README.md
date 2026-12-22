# Vision Test Layout

The test tree is organized by gate purpose rather than implementation
language:

- `pr/`: the three stable PR gates declared in `../test.yaml`;
- `golden/`: hardware-backed numerical golden tests, run when OpenCL or image
  preprocessing changes and before release;
- `unit/`: CTest unit and contract coverage grouped by subsystem;
- `benchmarks/`: benchmark binaries and their metric unit test;
- `scheduled/`: scheduled performance collection entry points;
- `cmake/`: build and embedded-source checks used by CTest;
- `support/`: helpers shared by multiple test categories;
- `data/`: small checked-in fixtures used by gate tests.

`tests/output/` is created by test runners only when an artifact is produced.
It must not be committed or kept as a source-tree placeholder.

The default PR gate remains:

```bash
# Run from the SDK root.
scripts/test/robot-test run components/model_zoo/vision --scope pr
```

For OpenCL or preprocessing changes, run the manual golden gate in addition
to the PR gate. The same gate is mandatory in the release scope:

```bash
# Run from the SDK root.
scripts/test/robot-test run components/model_zoo/vision \
  --scope manual
```

From the standalone vision repository, the equivalent golden entry point is
`bash tests/golden/run_opencl_preprocess_golden.sh`.

For Python packaging or build-option changes, run:

```bash
python3 -m unittest discover -s tests/unit/python -p test_wheel_metadata.py
(cd build && ctest -R vision_python_optional_build -V)
```

The first test requires setuptools but not a built wheel. The second requires a
configured CMake build with `BUILD_TESTS=ON`; it also checks Python opt-in
configurations when the corresponding development tools are available, and
reports skipped configurations. For native Python API tests, build and install
the matching wheel as described in the main README; ordinary `mm` no longer
builds it automatically.

MobileSAM prompt API contracts do not require weights or an AI Core. They use
lazy loading with missing model paths and verify prompt validation errors before
model loading. With the current library built and the matching Python package
installed:

```bash
cmake --build build --target vision_mobilesam_prompt_contract_test
(cd build && ctest -R vision_mobilesam_prompt_contract --output-on-failure)
python3 -m pytest -q tests/unit/python/test_python_prompt_inputs.py
```

The Python tests skip if the native extension is unavailable. An installed but
outdated extension fails the tests rather than silently skipping.
