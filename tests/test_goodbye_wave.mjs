import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isGoodbye, goodbyeWave, WAVE_DURATION } from '../goodbye-wave.mjs';

test('recognizes spoken farewells and departures in English and Japanese', () => {
  for (const text of ["I'm leaving", "I'm leaving now, see you later", "I have to go.",
    "I'm heading out", "I'm going to work now", 'Okay, bye!', 'Good night.', 'See you tomorrow',
    '行ってきます', 'じゃあね', 'バイバイ', 'おやすみなさい']) {
    assert.equal(isGoodbye(text), true, text);
  }
});

test('does not wave for ordinary mentions of going or leaving', () => {
  for (const text of ["I'm leaving my job next year", 'Where are you going?',
    'Tell me what goodbye means', 'I went to bed early', 'こんにちは', '']) {
    assert.equal(isGoodbye(text), false, text);
  }
});

test('wave eases in and out and animates the hand', () => {
  assert.equal(goodbyeWave(-1).weight, 0);
  assert.equal(goodbyeWave(0).weight, 0);
  assert.equal(goodbyeWave(WAVE_DURATION).weight, 0);
  assert.ok(goodbyeWave(1).weight > 0.99);
  assert.notEqual(goodbyeWave(1).bones.leftHand.z, goodbyeWave(1.2).bones.leftHand.z);
  // Aiko's left arm extends along local -X. With her actual upper/lower
  // arm lengths, the hand should rise above the shoulder and fold inward.
  const pose = goodbyeWave(1).bones;
  const upper = 1.28 + pose.leftUpperArm.z;
  const forearm = upper + 0.08 + pose.leftLowerArm.z;
  const dx = -0.2536 * Math.cos(upper) - 0.2266 * Math.cos(forearm);
  const dy = -0.2536 * Math.sin(upper) - 0.2266 * Math.sin(forearm);
  assert.ok(dy > 0.09 && dy < 0.16, `hand height relative to shoulder: ${dy}`);
  assert.ok(dx > -0.28 && dx < -0.10, `hand reach relative to shoulder: ${dx}`);
  assert.ok(pose.leftLowerArm.z > -2.6, 'elbow remains within its natural bending range');
  // In the VRM rest pose, the palm lies in the XZ plane. Wrist rotation
  // turns its normal towards the camera (the scene is rotated 180°).
  const palmLocalZ = Math.sin(pose.leftHand.x) * Math.cos(pose.leftHand.z);
  assert.ok(palmLocalZ < -0.7, `palm faces camera: ${palmLocalZ}`);
});
