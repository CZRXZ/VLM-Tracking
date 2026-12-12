# Verification status

This experimental alpha covers one tabletop RGB-D perception pipeline:
language grounding, local feature tracking, and appearance-based same-ID
recovery. It does not include robot control, grasping, ROS, benchmark truth
or the simulator's external model files. The historical tabletop illustration is documented in the [scene credits](../THIRD_PARTY_NOTICES.md#illustration-credits).

- [x] Build and install the wheel in a fresh environment.
- [x] Exercise the synthetic smoke test and local scripted HTTPS server.
- [x] Run the official DINOv2 checkpoint and score identity independently.
- [x] Compare false confirmations, visible coverage and same-ID recovery
  on a frozen procedural holdout.
- [x] Validate queue and timing telemetry using paced offline replay.
- [ ] Verify clear, ambiguous and missing prompts with a real cloud provider.
- [ ] Verify tracking identity and throughput on physical RGB-D/GPU hardware.

See [validation results](validation-results.md), [identity policy](identity-policy.md)
and the [live acceptance procedure](live-acceptance.md). Tests in synthetic
scenes do not establish camera performance or guarantee identity under
visually indistinguishable substitution.
