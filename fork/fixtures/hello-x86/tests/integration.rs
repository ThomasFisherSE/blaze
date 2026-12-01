#[test]
fn sorted_unique_works() {
    assert_eq!(hello_x86::sorted_unique(vec![5, 5, 4, -1]), vec![-1, 4, 5]);
}
