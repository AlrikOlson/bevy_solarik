use bevy_asset::Handle;
use bevy_camera::visibility::Visibility;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::query::{Added, Changed, Or};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
use bevy_mesh::Mesh;
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_reflect::{Reflect, prelude::ReflectDefault};
use bevy_render::sync_world::RenderEntity;
use bevy_render::sync_world::SyncToRenderWorld;
use bevy_transform::components::Transform;
use derive_more::derive::From;

/// The mesh that rays hit when this entity appears in a shadow or reflection.
///
/// Call [`super::prepare_raytracing_mesh`] before adding a mesh to assets.
/// It takes a triangle list with positions, normals and UVs, keeps any vertex
/// colours, and prepares the tangents and indices that rays use.
/// Give this component and Bevy’s `Mesh3d` the same handle to draw the same surface.
/// On a skinned or morphed entity, the renderer evaluates that instance once and
/// publishes its posed vertices to the raster, shadow, reflection and motion passes.
///
/// Uses [`MeshMaterial3d<StandardMaterial>`] by default. A custom raster material
/// can supply [`super::collimated::RaytracingMaterial3d`] as its ray-material override.
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(MeshMaterial3d<StandardMaterial>, Transform, Visibility, SyncToRenderWorld)]
pub struct RaytracingMesh3d(pub Handle<Mesh>);

/// Limits this entity's ray geometry to shadow rays. Spawn it with a
/// [`RaytracingMesh3d`] or [`super::RaytracingAssembly3d`] on an entity
/// without a raster mesh to make an invisible shadow caster. Bevy hierarchy
/// visibility still controls whether the caster participates at all.
#[derive(
    Component,
    Clone,
    Copy,
    Debug,
    Default,
    Reflect,
    bevy_render::extract_component::ExtractComponent,
)]
#[reflect(Component, Default)]
#[extract_app(bevy_render::RenderApp)]
#[extract_component_filter(Or<(Added<RaytracingShadowOnly>, Changed<RenderEntity>)>)]
pub struct RaytracingShadowOnly;
