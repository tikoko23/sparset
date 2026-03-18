//! Simple sparse set implementation.
//!
//! ```
//! # use sparset::SparseSet;
//! let mut s: SparseSet<_, 1024> = SparseSet::new();
//!
//! assert!(!s.has(0));
//!
//! s.insert(0, 23);
//! s.insert(2048, 37);
//! s.insert(512, 42);
//!
//! s[2048] = 23;
//!
//! assert_eq!(s[0], 23);
//! assert_eq!(s[512], 42);
//! assert_eq!(s[2048], 23);
//! ```

use std::ops::{Index, IndexMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
struct Idx(u32);

impl Idx {
    const NULL: Self = Self(u32::MAX);
}

impl Default for Idx {
    fn default() -> Self {
        Self::NULL
    }
}

#[derive(Debug, Clone)]
pub struct SparseSet<T, const PAGE_SIZE: usize = 1024> {
    dense: Vec<T>,
    dense_to_page: Vec<(u32, u32)>,
    sparse: Vec<Option<Box<[Idx; PAGE_SIZE]>>>,
}

impl<T, const PAGE_SIZE: usize> SparseSet<T, PAGE_SIZE> {
    /// Creates an empty [`SparseSet`].
    pub fn new() -> Self {
        Self {
            dense_to_page: vec![],
            dense: vec![],
            sparse: vec![],
        }
    }

    fn destruct_id(i: usize) -> (usize, usize) {
        (i / PAGE_SIZE, i % PAGE_SIZE)
    }

    fn get_idx(&self, i: usize) -> Idx {
        let (page_idx, subidx) = Self::destruct_id(i);

        let Some(page) = self.sparse.get(page_idx).unwrap_or(&None) else {
            return Idx::NULL;
        };

        page[subidx]
    }

    fn get_or_insert_page(&mut self, page_idx: usize) -> &mut Box<[Idx; PAGE_SIZE]> {
        if page_idx >= self.sparse.len() {
            self.sparse.resize(page_idx + 1, None);
        }

        self.sparse[page_idx].get_or_insert_with(|| Box::new([Idx::NULL; PAGE_SIZE]))
    }

    fn set_idx(&mut self, i: usize, idx: Idx) {
        let (page_idx, subidx) = Self::destruct_id(i);
        let page = self.get_or_insert_page(page_idx);

        page[subidx] = idx;
    }

    fn unset_idx(&mut self, i: usize) {
        let (page_idx, subidx) = Self::destruct_id(i);

        if page_idx >= self.sparse.len() {
            return;
        }

        let Some(page) = &mut self.sparse[page_idx] else {
            return;
        };

        page[subidx] = Idx::NULL;
    }

    /// Inserts or updates a value in the [`SparseSet`].
    pub fn insert(&mut self, i: usize, value: T) {
        match self.get_idx(i) {
            // Insertion
            Idx::NULL => {
                let (page_idx, subidx) = Self::destruct_id(i);

                self.dense.push(value);
                self.dense_to_page.push((page_idx as u32, subidx as u32));
                let val_idx = self.dense.len() - 1;

                self.set_idx(i, Idx(val_idx as u32));
            }
            // Update
            idx => {
                self.dense[idx.0 as usize] = value;
            }
        }
    }

    /// Accesses an element with the specified index.
    pub fn get(&self, i: usize) -> Option<&T> {
        match self.get_idx(i) {
            Idx::NULL => None,
            idx => Some(&self.dense[idx.0 as usize]),
        }
    }

    /// Accesses an element with the specified index.
    pub fn get_mut(&mut self, i: usize) -> Option<&mut T> {
        match self.get_idx(i) {
            Idx::NULL => None,
            idx => Some(&mut self.dense[idx.0 as usize]),
        }
    }

    /// Returns whether the specified index has been set.
    pub fn has(&self, i: usize) -> bool {
        self.get_idx(i) != Idx::NULL
    }

    /// Removes a value and returns it.
    pub fn remove(&mut self, i: usize) -> Option<T> {
        let idx = self.get_idx(i);

        if idx == Idx::NULL {
            return None;
        }

        // Make the old last element's id point to the new dense index.
        let (moved_page, moved_subidx) = self.dense_to_page[self.dense.len() - 1];
        self.sparse[moved_page as usize].as_mut().unwrap()[moved_subidx as usize] = idx;

        self.dense_to_page.swap_remove(idx.0 as usize);

        let val = self.dense.swap_remove(idx.0 as usize);
        self.unset_idx(i);

        Some(val)
    }

    /// Returns the number of indices stored.
    pub fn len(&self) -> usize {
        self.dense.len()
    }

    /// Iterates through all stored values in no particular order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.dense.iter()
    }

    /// Iterates through all stored values in no particular order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.dense.iter_mut()
    }

    /// Iterates through all stored indices in no particular order.
    pub fn iter_indices(&self) -> impl Iterator<Item = usize> {
        self.dense_to_page
            .iter()
            .map(|&(x, y)| x as usize * PAGE_SIZE + y as usize)
    }

    /// Iterates through all stored values and their indices, in no particular order.
    pub fn iter_enumerate(&self) -> impl Iterator<Item = (usize, &T)> {
        self.iter_indices().zip(self.iter())
    }

    /// Iterates through all stored values and their indices, in no particular order.
    pub fn iter_enumerate_mut(&mut self) -> impl Iterator<Item = (usize, &mut T)> {
        self.dense_to_page
            .iter()
            .map(|&(x, y)| x as usize * PAGE_SIZE + y as usize)
            .zip(self.dense.iter_mut())
    }
}

pub struct IntoIter<T> {
    items: <Vec<T> as IntoIterator>::IntoIter,
    indices: <Vec<(u32, u32)> as IntoIterator>::IntoIter,
    page_size: usize,
}

impl<T> Iterator for IntoIter<T> {
    type Item = (usize, T);

    fn next(&mut self) -> Option<Self::Item> {
        Some((
            self.indices
                .next()
                .map(|(x, y)| x as usize * self.page_size + y as usize)?,
            self.items.next()?,
        ))
    }
}

impl<T, const N: usize> IntoIterator for SparseSet<T, N> {
    type Item = (usize, T);
    type IntoIter = IntoIter<T>;

    /// Consumes the set and iterates through all values and indices, in no particular order.
    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            items: self.dense.into_iter(),
            indices: self.dense_to_page.into_iter(),
            page_size: N,
        }
    }
}

impl<T, const N: usize> FromIterator<(usize, T)> for SparseSet<T, N> {
    fn from_iter<Q: IntoIterator<Item = (usize, T)>>(iter: Q) -> Self {
        let mut s: SparseSet<_, N> = SparseSet::new();

        for (i, x) in iter {
            s.insert(i, x);
        }

        s
    }
}

impl<T, const N: usize> Index<usize> for SparseSet<T, N> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).expect("index not stored")
    }
}

impl<T, const N: usize> IndexMut<usize> for SparseSet<T, N> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.get_mut(index).expect("index not stored")
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn set<const P: usize>(pairs: &[(usize, i32)]) -> SparseSet<i32, P> {
        let mut s = SparseSet::new();
        for &(id, val) in pairs {
            s.insert(id, val);
        }
        s
    }

    #[test]
    fn insert_and_get() {
        let mut s: SparseSet<i32> = SparseSet::new();

        s.insert(0, 10);
        s.insert(5, 20);
        s.insert(1023, 30);

        assert_eq!(s.get(0), Some(&10));
        assert_eq!(s.get(5), Some(&20));
        assert_eq!(s.get(1023), Some(&30));
        assert_eq!(s.get(1), None);
    }

    #[test]
    fn insert_updates_existing_value() {
        let mut s: SparseSet<i32> = SparseSet::new();

        s.insert(7, 100);
        s.insert(7, 200);

        assert_eq!(s.get(7), Some(&200));
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn get_mut_allows_mutation() {
        let mut s: SparseSet<i32> = SparseSet::new();

        s.insert(3, 1);
        *s.get_mut(3).unwrap() += 99;

        assert_eq!(s.get(3), Some(&100));
    }

    #[test]
    fn has_returns_correct_bool() {
        let mut s: SparseSet<i32> = SparseSet::new();

        s.insert(42, 0);

        assert!(s.has(42));
        assert!(!s.has(41));
        assert!(!s.has(43));
    }

    #[test]
    fn remove_returns_value_and_cleans_up() {
        let mut s = set::<1024>(&[(1, 10), (2, 20), (3, 30)]);

        assert_eq!(s.remove(2), Some(20));
        assert_eq!(s.get(2), None);
        assert!(!s.has(2));
        assert_eq!(s.len(), 2);
        assert_eq!(s.dense_to_page.len(), 2);
    }

    #[test]
    fn remove_absent_key_returns_none() {
        let mut s: SparseSet<i32> = SparseSet::new();
        assert_eq!(s.remove(99), None);
    }

    #[test]
    fn remove_last_element() {
        let mut s = set::<1024>(&[(0, 1)]);
        assert_eq!(s.remove(0), Some(1));
        assert!(s.dense.is_empty());
        assert!(s.dense_to_page.is_empty());
    }

    #[test]
    fn remove_preserves_other_elements() {
        let mut s = set::<1024>(&[(10, 10), (20, 20), (30, 30)]);
        s.remove(10);

        assert_eq!(s.len(), 2);
        assert_eq!(s.get(20), Some(&20));
        assert_eq!(s.get(30), Some(&30));
        assert_eq!(s.get(10), None);
    }

    #[test]
    fn remove_first_element_swap_correctness() {
        let mut s = set::<1024>(&[(0, 0), (1, 1), (2, 2)]);

        s.remove(0);

        assert_eq!(s.len(), 2);
        assert_eq!(s.get(0), None);
        assert_eq!(s.get(1), Some(&1));
        assert_eq!(s.get(2), Some(&2));
    }

    #[test]
    fn repeated_remove_and_insert() {
        let mut s: SparseSet<i32> = SparseSet::new();

        for i in 0..8 {
            s.insert(i, i as i32 * 10);
        }

        s.remove(3);
        s.remove(5);
        s.insert(3, 99);

        assert_eq!(s.get(3), Some(&99));
        assert_eq!(s.get(5), None);

        for i in [0usize, 1, 2, 4, 6, 7] {
            assert_eq!(s.get(i), Some(&(i as i32 * 10)));
        }
    }

    #[test]
    fn cross_page_boundary() {
        let mut s: SparseSet<i32, 4> = SparseSet::new();

        s.insert(3, 30);
        s.insert(4, 40);

        assert_eq!(s.get(3), Some(&30));
        assert_eq!(s.get(4), Some(&40));
        assert_eq!(s.get(2), None);
        assert_eq!(s.get(5), None);
    }

    #[test]
    fn sparse_ids_across_many_pages() {
        let mut s: SparseSet<i32, 8> = SparseSet::new();
        let ids = [0usize, 7, 8, 15, 16, 100, 255];

        for &id in &ids {
            s.insert(id, id as i32);
        }

        for &id in &ids {
            assert_eq!(s.get(id), Some(&(id as i32)));
        }

        assert_eq!(s.get(1), None);
    }

    #[test]
    fn remove_across_pages() {
        let mut s: SparseSet<i32, 4> = SparseSet::new();

        s.insert(0, 1);
        s.insert(4, 2); // page 1
        s.insert(8, 3); // page 2

        s.remove(4);

        assert_eq!(s.get(0), Some(&1));
        assert_eq!(s.get(4), None);
        assert_eq!(s.get(8), Some(&3));
    }

    #[test]
    fn dense_and_index_stay_consistent_after_many_ops() {
        let mut s: SparseSet<usize, 16> = SparseSet::new();
        let n = 50usize;

        for i in 0..n {
            s.insert(i, i);
        }

        for i in (0..n).step_by(2) {
            s.remove(i);
        }

        assert_eq!(s.len(), n / 2);
        assert_eq!(s.dense_to_page.len(), n / 2);

        for i in (1..n).step_by(2) {
            assert_eq!(s.get(i), Some(&i));
        }

        for i in (0..n).step_by(2) {
            assert_eq!(s.get(i), None);
        }
    }

    #[test]
    fn mut_iter() {
        let mut s: SparseSet<usize> = SparseSet::new();

        for i in 0..64 {
            s.insert(i, i * 2);
        }

        for (i, x) in s.iter_enumerate_mut() {
            *x += i;
        }

        for i in s.iter_indices() {
            assert_eq!(s[i], i * 3);
        }
    }

    #[test]
    fn into_iter() {
        let s: SparseSet<_> = set(&[(0, 1), (2, 23)]);

        let v: Vec<_> = s.into_iter().collect();

        assert!(&v == &[(0, 1), (2, 23)] || &v == &[(2, 23), (0, 1)]);
    }

    #[test]
    fn from_iter() {
        let s: SparseSet<_, 1024> = SparseSet::from_iter([(0, 23), (1, 37)]);

        assert_eq!(s[0], 23);
        assert_eq!(s[1], 37);
    }

    #[test]
    fn index_ops() {
        let mut s: SparseSet<_> = set(&[(0, 1), (2, 23), (37, 37)]);

        assert_eq!(s[0], 1);
        assert_eq!(s[2], 23);
        assert_eq!(s[37], 37);

        for x in s.iter_mut() {
            *x *= 2;
        }

        assert_eq!(s[0], 2);
        assert_eq!(s[2], 46);
        assert_eq!(s[37], 74);
    }
}
