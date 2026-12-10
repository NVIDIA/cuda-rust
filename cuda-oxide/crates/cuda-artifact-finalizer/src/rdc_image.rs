/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bundle names of linked device images (RDC mode).
//!
//! The codegen backend writes a linked image at the final host link, and
//! the host library finds it again by its name. Both use the functions of
//! this module, so the name format has one definition.

/// Name prefix of a bundle that holds a linked device image (RDC mode).
///
/// In RDC mode a crate's own PTX or NVVM IR bundle can call a `#[device]`
/// function of another crate, so it is not complete alone. The final host
/// link joins such crates and embeds the result as one more bundle. Its
/// name is this prefix and then the names of the bundles it replaces (its
/// members); see [`rdc_linked_image_name`].
pub const RDC_LINKED_IMAGE_BUNDLE: &str = "cuda_oxide_rdc_linked_image_246e25db";

/// Separator between the prefix and each member in the name of a linked
/// image. A bundle name is a Cargo package name, which cannot have a `:`.
const RDC_MEMBER_SEPARATOR: char = ':';

/// The name of the linked image that replaces the bundles `members`.
///
/// ```text
/// members ["app", "math-lib"]  ->  "cuda_oxide_rdc_linked_image_246e25db:app:math-lib"
/// ```
pub fn rdc_linked_image_name<'a>(members: impl IntoIterator<Item = &'a str>) -> String {
    let mut name = RDC_LINKED_IMAGE_BUNDLE.to_string();
    for member in members {
        name.push(RDC_MEMBER_SEPARATOR);
        name.push_str(member);
    }
    name
}

/// The members of the linked image with the bundle name `name`; `None`
/// when `name` is not the name of a linked image. The inverse of
/// [`rdc_linked_image_name`].
pub fn rdc_linked_image_members(name: &str) -> Option<impl Iterator<Item = &str>> {
    let rest = name.strip_prefix(RDC_LINKED_IMAGE_BUNDLE)?;
    if !rest.is_empty() && !rest.starts_with(RDC_MEMBER_SEPARATOR) {
        return None;
    }
    Some(
        rest.split(RDC_MEMBER_SEPARATOR)
            .filter(|member| !member.is_empty()),
    )
}

/// True if `name` is the bundle name of a linked device image and not the
/// name of a crate's own bundle.
pub fn is_rdc_linked_image_name(name: &str) -> bool {
    rdc_linked_image_members(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name of a linked image lists its members, and only such a name
    /// reads back as a linked image.
    #[test]
    fn linked_image_names_list_their_members() {
        let name = rdc_linked_image_name(["app", "math-lib"]);
        assert_eq!(name, format!("{RDC_LINKED_IMAGE_BUNDLE}:app:math-lib"));
        let members: Vec<&str> = rdc_linked_image_members(&name).unwrap().collect();
        assert_eq!(members, ["app", "math-lib"]);
        assert!(is_rdc_linked_image_name(&name));
        assert!(!is_rdc_linked_image_name("app"));
        assert!(!is_rdc_linked_image_name(&format!(
            "{RDC_LINKED_IMAGE_BUNDLE}x"
        )));
    }
}
