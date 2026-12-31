"""Offline regression: run as a standalone process. Never use production projects."""
import asyncio
import os
import secrets
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx


async def check(root):
    owner, member, changed = [secrets.token_hex(16) for _ in range(3)]
    os.environ.update(STUDIO_WORKSPACE_ROOT=str(root), STUDIO_PASSWORD=owner)
    from app.config import StudioConfigManager
    cfg = StudioConfigManager()
    assert cfg.workspace_root == root.resolve()
    cfg.provision_member(member)
    original = cfg.config_path.read_bytes()
    # No personal seed material, live providers, or paid jobs in this test.
    with patch('app.assets.AssetManager._ensure_seeded'):
        from app.main import app, runners, cfg_mgr, current
    cfg_mgr.skill_config_path = root / 'no-provider'
    cfg_mgr.list_agy_models = lambda: []
    from app.auth import COOKIE_NAME
    from app.agent_runner import AgentRunner
    transport = httpx.ASGITransport(app=app)
    def client():
        return httpx.AsyncClient(transport=transport, base_url='http://studio.test')
    async with client() as a, client() as b, client() as other:
        login = '/api/auth/login'
        projects = '/api/projects'
        assert (await b.get(projects)).status_code == 401
        assert (await b.post(login, json={'password': 'wrong'})).status_code == 401
        for who, password, name in [(a, owner, 'owner'), (b, member, 'member')]:
            r = await who.post(login, json={'password': password})
            assert r.json()['account'] == name
            assert (await who.get('/api/auth/status')).json()['account'] == name
        async def make(who, title, script):
            r = await who.post(projects, json=dict(title=title, script=script, auto_start_plan=False))
            assert r.status_code == 200, r.text
            return r.json()
        await make(a, 'owner-only', 'private')
        assert (await b.get(projects)).json() == {'projects': []}
        assert (await b.get('/api/assets')).json()['avatars'] == []
        for suffix in ['', '/events', '/file/project.json']:
            assert (await b.get(projects + '/owner-only' + suffix)).status_code == 404
        assert (await b.post(projects + '/owner-only/actions/cancel')).status_code == 404
        assert (await b.get(projects + '/_studio/file/studio_config.json')).status_code == 404
        assert (await b.get(projects, headers={'X-Studio-Account': 'owner'})).status_code == 401
        assert (await b.put('/api/settings', json={})).status_code == 403
        assert (await b.get('/api/weiyun/status')).status_code == 403
        assert 'cos' not in (await b.get('/api/settings')).json()
        first, second = await asyncio.gather(make(a, 'same', 'A'), make(b, 'same', 'B'))
        assert first['folder_path'] != second['folder_path'] and not second['voice_id']
        assert (await b.post(projects + '/same/actions/merge', json={'segment_rel_paths': [], 'auto_upload_weiyun': True})).status_code == 403
        av = (await b.post('/api/assets/upload', data={'category':'avatars'}, files={'file': ('pic.png', b'test', 'image/png')})).json()
        assert (await b.get(av['url'])).content == b'test'
        assert (await a.get(av['url'])).status_code == 404
        async def mock_plan(self, job, project_id, prompt):
            await asyncio.sleep(0)
            assert current.get() is self
            self.emit(project_id, 'INFO', self.project_mgr.load_meta(project_id)['script'] + '-task')
        with patch.object(AgentRunner, '_run_agy', mock_plan):
            await asyncio.gather(*(x.post(projects + '/same/actions/plan', json={}) for x in (a,b)))
        for who, expected, other_text in [(a, 'A', 'B'), (b, 'B', 'A')]:
            d = (await who.get(projects + '/same')).json()
            assert d['script'] == expected and d['job']['status'] == 'done', d['job']
            assert expected + '-task' in str(d['logs']) and other_text + '-task' not in str(d['logs'])
            f = await who.get(projects + '/same/file/project.json')
            assert f.json()['script'] == expected and 'no-store' in f.headers['cache-control']
        other.cookies.set(COOKIE_NAME, b.cookies.get(COOKIE_NAME))
        for password, status in [(owner, 400), (changed, 200)]:
            r = await b.post('/api/auth/password', json=dict(old_password=member, new_password=password))
            assert r.status_code == status
        assert (await other.get(projects)).status_code == 401
        assert (await a.get(projects)).status_code == 200
        assert cfg.config_path.read_bytes() == original
        assert (await b.post('/api/auth/logout')).status_code == 200
        assert (await b.get(projects)).status_code == 401
        assert (await b.post(login, json={'password': changed})).status_code == 200
        assert len((await b.get(projects)).json()['projects']) == 1
        print('PASS: login, empty workspace, same-name projects, private files/assets/jobs, permissions, password rotation and logout')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='studio-test-') as directory:
        asyncio.run(check(Path(directory)))
