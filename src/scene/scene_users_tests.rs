//! The kept indexes against a recount from scratch after every change.
use super::*;
use bevy_asset::uuid::Uuid;

fn mesh(n: u64) -> AssetId<Mesh> {
    AssetId::from(Uuid::from_u128(u128::from(n) + 1))
}
fn material(n: u64) -> AssetId<StandardMaterial> {
    AssetId::from(Uuid::from_u128(u128::from(n) + 500))
}

/// A reference that holds only each slot's resources and derives the rest.
#[derive(Default)]
struct Recount {
    slots: Vec<Option<Use>>,
}
impl Recount {
    fn used_meshes(&self) -> HashSet<AssetId<Mesh>> {
        self.slots.iter().flatten().map(|u| u.mesh).collect()
    }
    fn used_materials(&self) -> HashSet<AssetId<StandardMaterial>> {
        self.slots.iter().flatten().map(|u| u.material).collect()
    }
    fn non_opaque(
        &self,
        any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool,
    ) -> HashSet<AssetId<Mesh>> {
        self.slots
            .iter()
            .flatten()
            .filter(|u| any_hit(u.material))
            .map(|u| u.mesh)
            .collect()
    }
}

fn minus<T: Copy + Eq + core::hash::Hash>(a: &HashSet<T>, b: &HashSet<T>) -> HashSet<T> {
    a.iter().filter(|x| !b.contains(*x)).copied().collect()
}

fn assert_matches(
    users: &SceneUsers,
    recount: &Recount,
    any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool,
) {
    for n in 0..8 {
        let expected: HashSet<u32> = recount
            .slots
            .iter()
            .enumerate()
            .filter(|(_, u)| u.is_some_and(|u| u.mesh == mesh(n)))
            .map(|(slot, _)| slot as u32)
            .collect();
        assert_eq!(users.mesh_users(&mesh(n)).collect::<HashSet<_>>(), expected);
        let expected: HashSet<u32> = recount
            .slots
            .iter()
            .enumerate()
            .filter(|(_, u)| u.is_some_and(|u| u.material == material(n)))
            .map(|(slot, _)| slot as u32)
            .collect();
        assert_eq!(
            users.material_users(&material(n)).collect::<HashSet<_>>(),
            expected
        );
    }
    assert_eq!(
        users.non_opaque_meshes().collect::<HashSet<_>>(),
        recount.non_opaque(any_hit)
    );
}

#[test]
fn indexes_and_transitions_equal_a_recount_through_random_changes() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut users = SceneUsers::default();
    let mut recount = Recount::default();
    let mut masked = [false; 8];
    for _frame in 0..400 {
        let (meshes, materials, non_opaque) = (
            recount.used_meshes(),
            recount.used_materials(),
            recount.non_opaque(&|m| masked[(0..8).find(|&n| material(n) == m).unwrap() as usize]),
        );
        for _ in 0..1 + next(6) {
            let slot = next(24) as u32;
            let used = (next(4) != 0).then(|| Use {
                mesh: mesh(next(8)),
                material: material(next(8)),
            });
            if recount.slots.len() <= slot as usize {
                recount.slots.resize(slot as usize + 1, None);
            }
            recount.slots[slot as usize] = used;
            let any_hit = |m| masked[(0..8).find(|&n| material(n) == m).unwrap() as usize];
            users.set(slot, used, &any_hit);
        }
        if next(5) == 0 {
            masked[next(8) as usize] ^= true;
            let any_hit = |m| masked[(0..8).find(|&n| material(n) == m).unwrap() as usize];
            users.refresh_any_hit(&any_hit);
        }
        let any_hit = |m| masked[(0..8).find(|&n| material(n) == m).unwrap() as usize];
        assert_matches(&users, &recount, &any_hit);
        let t = users.take_transitions();
        let (now_meshes, now_materials, now_non_opaque) = (
            recount.used_meshes(),
            recount.used_materials(),
            recount.non_opaque(&any_hit),
        );
        assert_eq!(t.started_meshes, minus(&now_meshes, &meshes));
        assert_eq!(t.stopped_meshes, minus(&meshes, &now_meshes));
        assert_eq!(t.started_materials, minus(&now_materials, &materials));
        assert_eq!(t.stopped_materials, minus(&materials, &now_materials));
        assert_eq!(t.non_opaque_started, minus(&now_non_opaque, &non_opaque));
        assert_eq!(t.non_opaque_stopped, minus(&non_opaque, &now_non_opaque));
    }
}

#[test]
fn a_moved_instance_changes_no_index() {
    let mut users = SceneUsers::default();
    let used = Use {
        mesh: mesh(1),
        material: material(1),
    };
    users.set(3, Some(used), &|_| true);
    users.take_transitions();
    users.set(3, Some(used), &|_| panic!("an unchanged slot asks nothing"));
    let t = users.take_transitions();
    assert!(t.started_meshes.is_empty() && t.non_opaque_started.is_empty());
    assert_eq!(users.mesh_users(&mesh(1)).collect::<Vec<_>>(), [3]);
}
