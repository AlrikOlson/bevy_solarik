#[path = "shader_graph.rs"]
mod shader_graph;
use super::{
    CACHE_BINDINGS, DIRECT_BINDINGS, INDIRECT_BINDINGS, PRIMARY_BINDINGS, SPECULAR_BINDINGS,
    VISIBILITY_BINDINGS,
};
use bevy_shader::ShaderDefVal;

#[test]
fn every_lighting_entry_point_fits_its_view_layout() {
    let mut graph = shader_graph::Graph::load();
    let mut optical_layouts = std::collections::HashMap::new();
    super::super::optical_reconstruction::Pipelines::new(|entry, layout| {
        optical_layouts.insert(entry, layout.clone());
        Default::default()
    });
    let stages = &[
        ("sky_sampling", &[24][..]),
        ("sky_update", &[][..]),
        ("caustic_trace", &[0][..]),
        ("caustic_resolve", super::CAUSTIC_RECEIVER_BINDINGS),
        ("subsurface_light", super::SUBSURFACE_BINDINGS),
        ("direct_light", super::DIRECT_LIGHT_BINDINGS),
        ("presample_light_tiles", super::PROPOSAL_BINDINGS),
        ("world_cache_compact", CACHE_BINDINGS),
        ("world_cache_priority", CACHE_BINDINGS),
        ("world_cache_update", CACHE_BINDINGS),
        ("restir_di", DIRECT_BINDINGS),
        ("light_confidence", super::LIGHT_CHANGE_BINDINGS),
        ("restir_gi", INDIRECT_BINDINGS),
        ("specular_gi", SPECULAR_BINDINGS),
        ("mirror_visibility", super::MIRROR_BINDINGS),
        ("opaque_filter", &[][..]),
        ("opaque_sampling", &[][..]),
        ("compose", super::COMPOSE_BINDINGS),
        ("camera_visibility", VISIBILITY_BINDINGS),
        ("primary_glass", PRIMARY_BINDINGS),
        ("optical_reconstruction", PRIMARY_BINDINGS),
        ("primary_foliage", PRIMARY_BINDINGS),
        ("resolve_dlss_rr_textures", INDIRECT_BINDINGS),
    ];
    for &(stage, slots) in stages {
        for (extended, borrowed) in [(false, false), (true, false), (true, true)] {
            if borrowed && stage != "restir_gi" {
                continue;
            }
            if stage == "resolve_dlss_rr_textures" && !extended {
                continue;
            }
            let mut defs = vec![
                ShaderDefVal::UInt(
                    "WORLD_CACHE_SIZE".into(),
                    super::super::WORLD_CACHE_SIZE as u32,
                ),
                ShaderDefVal::UInt("RASTER_SUBPIXEL_BITS".into(), 8),
                "BINDLESS_SURFACE_DETAIL".into(),
                "FOLIAGE_TRANSMISSION".into(),
            ];
            if extended {
                defs.extend(
                    [
                        "RAY_MATERIAL_FOOTPRINTS",
                        "REGIONAL_HISTORY",
                        "ADAPTIVE_CACHE_BUDGET",
                        "DLSS_RR_GUIDE_BUFFERS",
                    ]
                    .map(Into::into),
                );
            }
            if matches!(stage, "restir_gi" | "specular_gi") {
                defs.push("VIEW_LIGHT_PROPOSALS".into());
            }
            if matches!(
                stage,
                "optical_reconstruction" | "primary_glass" | "primary_foliage" | "specular_gi"
            ) {
                defs.push("FOCUSED_SURFACES".into());
            }
            if stage == "specular_gi" && !extended {
                defs.extend(
                    [
                        "NATIVE_MIRROR_SAMPLING",
                        "OPAQUE_TRANSPORT",
                        "TRIANGLES_ONLY",
                    ]
                    .map(Into::into),
                );
            }
            if stage == "optical_reconstruction" {
                defs.retain(|d| *d != ShaderDefVal::from("DLSS_RR_GUIDE_BUFFERS"));
                defs.extend(["DEFER_OPTICAL_LIGHTING", "FULL_COVERAGE_TRIANGLES"].map(Into::into));
                if !extended {
                    defs.push("UNTEXTURED_TRIANGLES".into());
                }
            }
            if matches!(stage, "world_cache_priority" | "world_cache_update") {
                defs.push("WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into());
            }
            if stage == "world_cache_compact" {
                defs.push("WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into());
            }
            if stage == "world_cache_update" {
                defs.push("WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME".into());
            }
            if stage == "restir_gi" {
                defs.push("WORLD_CACHE_FIRST_BOUNCE_LIGHT_LEAK_PREVENTION".into());
                if borrowed {
                    defs.push("CAMERA_CACHE_SOURCE".into());
                }
            }
            let (module, info) = graph.validate(&format!("bevy_solarik::realtime::{stage}"), &defs);
            for (idx, ep) in module.entry_points.iter().enumerate() {
                let uses = info.get_entry_point(idx);
                let view_slots = if stage == "opaque_sampling" {
                    match ep.name.as_str() {
                        "classify_samples" | "finish_dispatch" => super::SHADING_MAP_BINDINGS,
                        "publish_samples" => super::SHADING_COPY_BINDINGS,
                        other => panic!("missing sampling layout for {other}"),
                    }
                } else {
                    slots
                };
                let scratch =
                    (stage == "optical_reconstruction").then(|| &optical_layouts[ep.name.as_str()]);
                for (handle, global) in module.global_variables.iter() {
                    let Some(binding) = global.binding else {
                        continue;
                    };
                    if uses[handle].is_empty() {
                        continue;
                    }
                    if binding.group == 2
                        && let Some(layout) = scratch
                    {
                        assert!(
                            layout
                                .entries
                                .iter()
                                .any(|slot| slot.binding == binding.binding),
                            "{stage} {} needs scratch binding {}",
                            ep.name,
                            binding.binding
                        );
                    }
                    if binding.group == 1 {
                        assert!(
                            view_slots.contains(&binding.binding),
                            "{stage} {} needs view binding {}",
                            ep.name,
                            binding.binding
                        );
                        let source_cache =
                            borrowed && ep.name == "initial_and_temporal" && binding.binding == 5;
                        if source_cache {
                            assert!(
                                !uses[handle].contains(wgpu::naga::valid::GlobalUse::WRITE),
                                "new camera writes the source view's cache"
                            );
                        }
                        if binding.binding == 14 || source_cache {
                            let wgpu::naga::TypeInner::Struct { span, ref members } =
                                module.types[global.ty].inner
                            else {
                                panic!("expected world-cache storage struct")
                            };
                            use super::super::world_cache as cache;
                            let offset = |name: &str| {
                                u64::from(
                                    members
                                        .iter()
                                        .find(|m| m.name.as_deref() == Some(name))
                                        .unwrap()
                                        .offset,
                                )
                            };
                            assert_eq!(offset("sky_revisions"), cache::SKY_REVISIONS_OFFSET);
                            assert_eq!(offset("occupied"), cache::PRESSURE_OFFSET);
                            assert_eq!(offset("records"), cache::RECORDS_OFFSET);
                            assert_eq!(u64::from(span), cache::cache_bytes(1));
                        }
                    }
                }
            }
        }
    }
}
