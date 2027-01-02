use cortex_core::{Config, CortexReasoner};

#[test]
fn zero_refresh_interval_is_rejected_before_tensor_updates() {
    let config = Config {
        refresh_every_active: 0,
        ..Config::default()
    };
    let error = CortexReasoner::new(config).unwrap_err();
    assert!(error.contains("refresh_every_active"));
}

#[test]
fn nonfinite_steps_leave_trained_state_unchanged() {
    let config = Config {
        dim: 2,
        ..Config::default()
    };
    let mut model = CortexReasoner::new(config).unwrap();
    model.step(&[0.0, 0.0], Some(1.0)).unwrap();
    let before = serde_json::to_value(model.snapshot()).unwrap();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(model.step(&[value, 0.0], Some(1.0)).is_err());
        assert_eq!(serde_json::to_value(model.snapshot()).unwrap(), before);
        assert!(model.step(&[0.0, 0.0], Some(value)).is_err());
        assert_eq!(serde_json::to_value(model.snapshot()).unwrap(), before);
    }
    let read = model.step(&[0.0, 0.0], None).unwrap();
    assert!(read.prediction.is_finite());
    assert_eq!(model.t, 2);
}
