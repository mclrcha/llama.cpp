import { ChatService } from '#lib/services/chat.service.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/stores/settings/index.svelte.ts', () => ({
	settingsStore: { config: { apiKey: '' } }
}));

beforeEach(() => {
	settingsStore.config.apiKey = '';
});

afterEach(() => {
	vi.unstubAllGlobals();
});

describe('slot checks before pre-encoding', () => {
	it('authenticates with the current key and respects busy slots in router mode', async () => {
		const signal = new AbortController().signal;
		const fetchMock = vi.fn(async (_url: unknown, init?: RequestInit) => {
			const authorized = new Headers(init?.headers).get('Authorization') === 'Bearer test-key';

			return authorized
				? Response.json([{ is_processing: true }])
				: new Response(null, { status: 401 });
		});

		vi.stubGlobal('fetch', fetchMock);
		settingsStore.config.apiKey = ' test-key ';

		expect(await ChatService.areAllSlotsIdle('org/model name', signal)).toBe(false);
		expect(fetchMock).toHaveBeenCalledWith(
			expect.stringContaining('model=org%2Fmodel%20name'),
			expect.objectContaining({ signal })
		);
	});

	it('also authenticates a single-model server without a model query', async () => {
		settingsStore.config.apiKey = 'test-key';
		const fetchMock = vi.fn(async () => Response.json([{ is_processing: false }]));

		vi.stubGlobal('fetch', fetchMock);

		expect(await ChatService.areAllSlotsIdle()).toBe(true);
		expect(fetchMock).toHaveBeenCalledWith(
			expect.not.stringContaining('?'),
			expect.objectContaining({ headers: { Authorization: 'Bearer test-key' } })
		);
	});

	it('keeps the fallback when the server does not expose slots', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn(async () => new Response(null, { status: 404 }))
		);

		expect(await ChatService.areAllSlotsIdle()).toBe(true);
	});
});
