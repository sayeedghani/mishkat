// Spaced repetition (SM-2 style). Pure function: easy to test or swap for FSRS later.
export const MIN = 60_000, DAY = 86_400_000;
export const GRADES = ['again', 'hard', 'good', 'easy'];

// state: {ease, interval (days, 0 = still learning), due (ms)}; null for a new word
export function schedule(state, grade, now = Date.now()) {
  let { ease, interval } = state ?? { ease: 2.5, interval: 0 };
  const next = (days, e) => ({ ease: Math.max(1.3, e), interval: days, due: now + days * DAY });

  if (grade === 'again') return { ...next(0, interval ? ease - 0.2 : ease), due: now + MIN };
  if (interval === 0) {
    if (grade === 'hard') return { ...next(0, ease), due: now + 10 * MIN };
    return next(grade === 'good' ? 1 : 4, ease);
  }
  const hard = Math.max(interval + 1, Math.round(interval * 1.2));
  const good = Math.max(hard + 1, Math.round(interval * ease));
  const easy = Math.max(good + 1, Math.round(interval * ease * 1.3));
  if (grade === 'hard') return next(hard, ease - 0.15);
  if (grade === 'good') return next(good, ease);
  return next(easy, ease + 0.15);
}
