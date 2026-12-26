// Delivery tags take priority for a sentence; the reply emoji supplies a fallback.
export function emotionFor(text, fallback = 'neutral') {
  const tags = [...(text || '').matchAll(/\[([^\]]+)\]/g)].map(m => m[1].toLowerCase());
  for (const tag of tags) {
    if (/angry|anger/.test(tag)) return 'angry';
    if (/sad|sorrow|cry|trembling/.test(tag)) return 'sad';
    if (/gasp|alarm|surpris|fear|scared/.test(tag)) return 'surprised';
    if (/playful|teasing|chuckle|giggle|amused|cheerful|bright|happy/.test(tag)) return 'happy';
    if (/calm|gentle|relieved|drowsy|whisper|soft/.test(tag)) return 'relaxed';
  }
  const match = (text || '').trimStart().match(/^(?:[😊😄😁😃🙂🤗🥰😍😌😴😔😢😭😞😟😠😡🤬😮😲😳😱🤔😏😉])/u);
  const face = match?.[0];
  if (!face) return fallback;
  if ('😊😄😁😃🙂🤗🥰😍😏😉'.includes(face)) return 'happy';
  if ('😔😢😭😞😟'.includes(face)) return 'sad';
  if ('😠😡🤬'.includes(face)) return 'angry';
  if ('😮😲😳😱'.includes(face)) return 'surprised';
  if ('😌😴'.includes(face)) return 'relaxed';
  return 'neutral';
}
