# Copyright (c) 2024-2026 Ben Ashbaugh
#
# SPDX-License-Identifier: MIT

add_opencl_sample(
    TEST
    NUMBER 999
    TARGET svmalignment
    VERSION 200
    CATEGORY svm
    SOURCES main.cpp
    LIBS OpenCLExt)
