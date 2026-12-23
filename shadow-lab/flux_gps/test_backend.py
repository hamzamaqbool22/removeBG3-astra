"""Exercise the actual ASGI routes with only the GPU job replaced."""
import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import backend

async def call(path,body=b'',headers=()):
    events=[]
    consumed = False
    async def receive():
        nonlocal consumed
        if consumed:
            await asyncio.Event().wait()
        consumed = True
        return {'type':'http.request','body':body,'more_body':False}
    async def send(event):
        events.append(event)
    await backend.app(dict(type='http',method='POST' if body else 'GET',path=path,scheme='http',
        query_string=b'',headers=[*headers,(b'content-type',b'multipart/form-data; boundary=example')]),receive,send)
    return events[0]['status'],b''.join(e.get('body',b'') for e in events)

class BackendTests(unittest.TestCase):
    def test_protected_routes(self):
        with patch.dict(backend.os.environ,{'VEHICLE_API_KEY':'test-secret'}):
            url='/v1/images/00000000-0000-0000-0000-000000000000/final'
            self.assertEqual(asyncio.run(call(url))[0],401)
            self.assertEqual(asyncio.run(call(url,headers=[(b'authorization',b'Bearer test-secret')]))[0],404)
            self.assertEqual(asyncio.run(call('/'))[0],200)

    @patch.dict(backend.os.environ,{'VEHICLE_API_KEY':''})
    def test_default_and_premium_http(self):
        buf=io.BytesIO()
        Image.new('RGB',(80,80),'white').save(buf,'PNG')
        def fake(data,premium,job,prompt,ai_shadows):
            self.assertEqual(prompt, text.strip())
            self.assertEqual(data,buf.getvalue())
            job.mkdir()
            for key,relative in backend.FILES.items():
                if key=='premium' and not premium: continue
                if key=='ai_shadows' and not ai_shadows: continue
                target=job/relative
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
            backend.write_json(job/'summary.json',dict(status='complete',wall_seconds=1))
        with tempfile.TemporaryDirectory() as tmp,patch.object(backend,'OUTPUT',Path(tmp)),patch.object(backend,'execute',fake):
            for premium, ai, text in [(False,False,''), (True,False,'   '), (False,True,' a sunny café terrace '), (True,True,'snowy mountains')]:

                body=b'--example\r\nContent-Disposition: form-data; name="image"; filename="car.png"\r\n\r\n'+buf.getvalue()+b'\r\n'
                if text:
                    body += b'--example\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n'+text.encode()+b'\r\n'
                if premium:body+=b'--example\r\nContent-Disposition: form-data; name="premium"\r\n\r\ntrue\r\n'
                if ai:body+=b'--example\r\nContent-Disposition: form-data; name="ai_shadows"\r\n\r\ntrue\r\n'
                status,data=asyncio.run(call('/v1/images',body+b'--example--\r\n'))
                self.assertEqual(status,200,data)
                result=json.loads(data)
                expected={'flux','final'}
                for key,enabled in [('premium',premium),('ai_shadows',ai)]:
                    self.assertEqual(result[key],enabled)
                    if enabled:
                        expected.add(key)
                    else:
                        self.assertEqual(asyncio.run(call('/v1/images/'+result['id']+'/'+key))[0],404)
                self.assertEqual(set(result['images']),expected)
                for url in [result['background'],*result['images'].values()]:
                    self.assertEqual(asyncio.run(call(url)),(200,buf.getvalue()))
                if not premium:
                    self.assertEqual(asyncio.run(call('/v1/images/'+result['id']+'/own'))[0],404)

    def test_prompt_is_one_literal_argument(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(backend.subprocess, 'run') as launch:
            prompt = '--premium "snow" & café'
            backend.execute(b'photo', False, Path(tmp)/'job', prompt)
            args = launch.call_args.args[0]
            self.assertEqual(args[-1], '--prompt=' + prompt)
            self.assertNotIn('--premium', args)
            self.assertNotIn('--ai-shadows', args)
            backend.execute(b'photo', True, Path(tmp)/'both', '', True)
            args = launch.call_args.args[0]
            self.assertIn('--premium', args)
            self.assertIn('--ai-shadows', args)
