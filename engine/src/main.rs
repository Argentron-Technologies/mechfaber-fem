// mechfaber-fem: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-fem, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! The program `mechfaber-fem`; what it does is in the library.

static ENGINE: mechfaber_fem::Engine = mechfaber_fem::Engine { program: "mechfaber-fem", version: env!("CARGO_PKG_VERSION"), ops: &mechfaber_fem::OPS };

fn main() {
    ENGINE.main();
}
