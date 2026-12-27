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
  assert.ok(goodbyeWave(1).bones.leftUpperArm.z < -1);
});
