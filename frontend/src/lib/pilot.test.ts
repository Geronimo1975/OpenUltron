import { expect, it, vi } from 'vitest';

const native = vi.hoisted(() => ({ calls: [] as [string, unknown][], fail: false }));
vi.mock('@tauri-apps/api/core', () => ({
  Channel: class {},
  invoke: async (c: string, a: unknown) => {
    native.calls.push([c, a]);
    if (native.fail) throw { message: 'off' }; // as Android's plugins do
    return { said: 'Alarm set.' };
  },
}));

import { loadLink } from './phone';
import { fly, pilotRoutes } from './pilot';

const NV = `nvapi-${'a'.repeat(40)}`;
const link = { ...loadLink(), nvidia: NV, gemmaFirst: true };

it('hands the request and only cloud AIs to the phone', async () => {
  expect(pilotRoutes(link, {}).every((r) => r.url.startsWith('https://') && r.key === NV)).toBe(true);
  expect(pilotRoutes(link, {}).length).toBeGreaterThan(0);
  expect(await fly('set an alarm', link, new AbortController().signal)).toBe('Alarm set.');
  expect(native.calls[0]).toMatchObject(['plugin:ultronpilot|fly', { request: 'set an alarm' }]);
});

it('says what is missing', async () => {
  native.calls.length = 0;
  expect(await fly('x', { ...link, nvidia: '' }, new AbortController().signal)).toContain('AI key');
  expect(native.calls).toEqual([]);
  native.fail = true;
  expect(await fly('x', link, new AbortController().signal)).toContain('switched off');
});
