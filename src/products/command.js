// A command may wrap between words, or after the owner in an address, never inside a name.
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;'), one = (s) => `<span class="wd">${esc(s)}</span>`;
export const sh = (cmd) => cmd.split(' ').map((w) => w.split(/(?<=xiatiandeairen\/)/).map(one).join('<wbr>')).join(' ');
