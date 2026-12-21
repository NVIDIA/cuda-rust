/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Named launch profiles shared by the fused QKV and NVFP4 MoE examples.

use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackwellProfile {
    Default,
    B200,
    Ctk135,
}

impl FromStr for BlackwellProfile {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "default" => Ok(Self::Default),
            "b200" => Ok(Self::B200),
            "ctk13.5" => Ok(Self::Ctk135),
            _ => Err("profile must be default, b200 or ctk13.5"),
        }
    }
}

impl BlackwellProfile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::B200 => "b200",
            Self::Ctk135 => "ctk13.5",
        }
    }

    pub fn check_device(self, capability: (i32, i32)) -> Result<(), &'static str> {
        match (self, capability) {
            (Self::Default, _) | (Self::B200 | Self::Ctk135, (10, 0)) | (Self::Ctk135, (12, 1)) => {
                Ok(())
            }
            (Self::B200, _) => Err("the b200 profile requires an SM100 device"),
            (Self::Ctk135, _) => Err("the ctk13.5 profile supports SM100 and SM121"),
        }
    }
}
