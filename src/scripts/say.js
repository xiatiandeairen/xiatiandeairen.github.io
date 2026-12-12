/** Changes what the robot with this id says; the bubble pops when the words are new. */
export function say(id, text) {
  const bubble = document.querySelector(`#${id} .says`);
  if (bubble.textContent === text) return;
  bubble.textContent = text;
  bubble.classList.remove('pop');
  void bubble.offsetWidth; // restarts the animation
  bubble.classList.add('pop');
}
