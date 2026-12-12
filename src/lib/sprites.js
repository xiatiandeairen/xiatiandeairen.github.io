// Pixel art shared by the 3D story and the flat page. Each letter is a colour slot: K ink, W white, S skin,
// R red, F face plate, "." empty.
export const ME = [
  '....KKKKKKKK....',
  '...KKKKKKKKKK...',
  '..KKKKKKKKKKKK..',
  '..KKSSSSSSSSKK..',
  '..SSSSSSSSSSSS..',
  '.KKKKKKKKKKKKKK.',
  '.KWKKKKKKWKKKKK.',
  '..KKKKKSSKKKKK..',
  '..SSSSSSSSSSSS..',
  '..SSSSSRRRSSSS..',
  '...SSSSSSSSSS...',
  '....SSSSSSSS....',
  '..KKKKKKKKKKKK..',
  '.KKKKKKKKKKKKKK.',
  'KKKKKKKKKKKKKKKK',
];

export const ROBOT = [
  '.....K.....',
  '....KKK....',
  '.KKKKKKKKK.',
  'KKFFFFFFFKK',
  'KKFKKFKKFKK',
  'KKFFFFFFFKK',
  'KKFFKKKFFKK',
  '.KKKKKKKKK.',
  '..K.....K..',
];

const pixels = ROBOT.flatMap((row, y) => [...row].map((c, x) => (c === 'K' ? `M${x} ${y}h1v1h-1z` : ''))).join('');

/** The robot as an inline SVG that takes the text colour around it. */
export const robot = (width = 48) =>
  `<svg class="bot" width="${width}" viewBox="0 0 11 9" aria-hidden="true"><path fill="currentColor" d="${pixels}"/></svg>`;
