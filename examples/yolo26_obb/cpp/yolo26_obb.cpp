/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../common/yolo_obb_example.h"

int main(int argc, char* argv[]) {
    return vision_example::run_yolo_obb(argc, argv, "yolo26_obb_result.jpg");
}
