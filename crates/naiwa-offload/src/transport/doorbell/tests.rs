//! Doorbell GPU round-trip and backpressure tests.

use candle_core::{DType, Device, Tensor};

use super::*;

#[test]
fn topk_doorbell_round_trips_ids_and_weights() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let Ok(Some(bell)) = Doorbell::topk(&dev, 8) else {
        return;
    };
    let ids = Tensor::new(&[3u32, 7, 1, 5], &dev).unwrap();
    let ws = Tensor::new(&[0.5f32, 0.25, 0.125, 0.0625], &dev).unwrap();
    let (got_ids, got_ws) = bell.publish_and_read(&ids, &ws, 4).unwrap();
    assert_eq!(got_ids, vec![3, 7, 1, 5]);
    assert_eq!(got_ws, vec![0.5, 0.25, 0.125, 0.0625]);
}

#[test]
fn activation_doorbell_round_trips_and_drops_superseded() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let Ok(Some(bell)) = Doorbell::activation(&dev, 4) else {
        return;
    };
    for expected in 0u32..3 {
        let values: Vec<f32> = (0..4).map(|i| expected as f32 * 10.0 + i as f32).collect();
        let src = Tensor::from_vec(values.clone(), 4, &dev).unwrap();
        let (sh, seq) = bell
            .publish_activation(&src, 4)
            .unwrap()
            .expect("ring has space");
        assert_eq!(seq, expected);
        assert_eq!(sh.read_activation(seq, 4).unwrap(), values);
    }
    // Superseding: publish two jobs before reading the first -> first is skipped, second returns.
    let v1 = vec![1.0f32, 2.0, 3.0, 4.0];
    let v2 = vec![5.0f32, 6.0, 7.0, 8.0];
    let (sh1, seq1) = bell
        .publish_activation(&Tensor::from_vec(v1, 4, &dev).unwrap(), 4)
        .unwrap()
        .unwrap();
    let (sh2, seq2) = bell
        .publish_activation(&Tensor::from_vec(v2.clone(), 4, &dev).unwrap(), 4)
        .unwrap()
        .unwrap();
    assert!(sh1.read_activation(seq1, 4).is_none());
    assert_eq!(sh2.read_activation(seq2, 4).unwrap(), v2);
}

#[test]
fn result_doorbell_copies_host_payload_to_the_device() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let Ok(Some(bell)) = Doorbell::result(&dev, 4) else {
        return;
    };
    let dst = Tensor::zeros(4, DType::F32, &dev).unwrap();
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let seq = bell.next_seq();
    assert_eq!(seq, 1);
    assert!(bell.publish_result(Some(&values), seq));
    bell.wait_copy(seq, 4, &dst).unwrap();
    dev.synchronize().unwrap();
    assert_eq!(dst.to_vec1::<f32>().unwrap(), values);
    assert!(bell.consumed() >= seq, "consumed = {}", bell.consumed());
}

#[test]
fn result_doorbell_backpressure_waits_for_consumed_and_then_drops() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let Ok(Some(bell)) = Doorbell::result(&dev, 4) else {
        return;
    };
    let depth = bell.depth() as u32;
    let values = [1.0f32, 2.0, 3.0, 4.0];
    for seq in 1..=depth {
        assert!(bell.publish_result(Some(&values), seq));
    }
    assert!(
        !bell.publish_result(Some(&values), depth + 1),
        "a full ring must refuse the payload instead of overwriting an unread slot"
    );
    let dst = Tensor::zeros(4, DType::F32, &dev).unwrap();
    bell.wait_copy(depth + 1, 4, &dst).unwrap();
    dev.synchronize().unwrap();
    assert!(bell.consumed() >= depth + 1);
    assert!(bell.publish_result(Some(&values), depth + 2));
}
