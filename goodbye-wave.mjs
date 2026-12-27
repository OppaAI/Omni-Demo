// A farewell is taken from the user's speech transcript, never Aiko's reply.
export function isGoodbye(text) {
  const s = String(text || '').normalize('NFKC').toLowerCase()
    .replace(/[’‘]/g, "'").trim();
  if (!s) return false;
  const goodbye = /(?:^|[.!?,]\s*|\b(?:okay|ok|well|alright|so|then|and)\s+)(?:good\s*bye|bye(?:\s*bye)?|good\s*night|see\s+you(?:\s+(?:later|soon|tomorrow|next\s+time))?|take\s+care)(?=$|[.!?,\s])/u;
  const leaving = /\b(?:i(?:'m| am)|i've got to|i have to|i need to|i gotta|i(?:'ll| will))\s+(?:go(?:ing)?(?:\s+(?:now|out|to\s+(?:bed|work|sleep)|home))?|leav(?:e|ing)(?:\s+now)?|going\s+to\s+leave|head(?:ing)?\s+(?:out|off|home)|be\s+(?:going|leaving)|be\s+off|off(?:\s+to\s+work)?)(?:\s+now)?(?=$|[.!?,])/u;
  const japanese = /(?:行ってきます|いってきます|行かなきゃ|行かなくちゃ|もう行く|そろそろ(?:行く|出かける)|またね|また明日|じゃあね|さようなら|さよなら|バイバイ|おやすみ(?:なさい)?)/u;
  return goodbye.test(s) || leaving.test(s) || japanese.test(s);
}

export const WAVE_DURATION = 4.2;

// Euler offsets are blended with the avatar's existing rest and idle pose.
export function goodbyeWave(time) {
  if (!Number.isFinite(time) || time < 0 || time >= WAVE_DURATION)
    return { weight: 0, bones: {} };
  const ease = x => { const p = Math.max(0, Math.min(1, x)); return p * p * (3 - 2 * p); };
  const weight = Math.min(ease(time / 0.65), ease((WAVE_DURATION - time) / 0.8));
  const wag = Math.sin(Math.max(0, time - 0.65) * Math.PI * 2 * 1.25);
  return {
    weight,
    bones: {
      // Fold the elbow so the hand rises beside the face, rather than
      // lifting the entire arm above the camera framing.
      leftUpperArm: { x: 0, y: 0, z: -0.93 * weight },
      leftLowerArm: { x: 0, y: 0, z: -2.43 * weight },
      leftHand: { x: -1.1 * weight, y: 0, z: (0.43 + 0.18 * wag) * weight },
    },
  };
}
