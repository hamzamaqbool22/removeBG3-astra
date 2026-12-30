"""Build a resumable ZIP of aligned originals, BiRefNet cutouts and FLUX clean plates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
import csv
import fcntl
import hashlib
import io
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from common import (CACHE, DEFAULT_SCENE, MODEL_REV, ROOT, read_json,
                    reference_image, save_image, write_json)


# The complete set of source links is embedded here so only this script needs to be pushed.
IMAGES_BY_BODY_TYPE = {
    'suvs': [
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/wq8yv6IkdL0OSgVehtTJkHrnqts.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/ChZwKwgJGZ0vGlYyT8uVYfqaArI.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/kwl8PGJL3GYXPRfNQurxLlmgvDQ.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/BYTDtPUMNzQLlUX0aBigczWsOoM.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/jfQT502hUWUUhiDXqDnFjxFRL2s.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/pEouU2UVHIBY4eZlp76tytZuju4.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/9xPn3ofLdUp0nsenB_x8eJcUs50.jpg',
        'https://platform.cstatic-images.com/xxlarge/in/v2/88e67cd3-9c97-5606-bfdb-537039901e60/a674a9d5-5ba8-4ecd-ab34-b1ae44ec7e0f/hFB0nnr3dNuUF1OF3GT2vsA5M08.jpg',
        'https://images2.autotrader.com/hn/c/18c19c941f1f4776b8edb7517e787d0b.jpg?ps=1.p1.4068383114.KIz09UNIaoCIYpHFi1ISxe1u6s7CZByeRpRGco18lHrWdBidXR8rbS2Qc2lH1gxg-edcot8xDb28YFDpXtO2DA',
        'https://images2.autotrader.com/hn/c/b0f91802f8f4424db34d1b95c0141ce0.jpg?ps=1.p1.4068383114.3RwJLtBAXP1Y5CH2v-xvLF8eG4aq1Ap9dyFD_j2oVs3GlTh3a8XbJnjEDOnmlnhfuLCwpGLpANccjga2nPpgCw',
        'https://images2.autotrader.com/hn/c/d78a27bae774406f91990b6b6741fb4d.jpg',
        'https://images2.autotrader.com/hn/c/c31c487045b0408fa41e6ae716730bf7.jpg',
        'https://images2.autotrader.com/hn/c/d763e83b0ae5483981385ad06c5550dc.jpg',
        'https://images2.autotrader.com/hn/c/8eef86485856454f835b5dda528360b9.jpg',
        'https://images2.autotrader.com/hn/c/a8e74c3b9ceb478382618691dd4eca3b.jpg',
        'https://images2.autotrader.com/hn/c/37dc5040e6b34e4ea50435dbd5adc14b.jpg',
        'https://images2.autotrader.com/hn/c/3aa3dc4668fb4fa9b9a2a874a0ac27c5.jpg',
        'https://images2.autotrader.com/hn/c/6517268bdbb447e2bc5f4ead76de1736.jpg?ps=1.p1.4068383114.4TQb7zLO-MS7YaaozsSaY_0Hg7i7zdFvoBgVYApaec2EqZegvbYfsZvYAn1Mz6n6EY8GITgu4k7mhdLEXUnBBA',
        'https://images2.autotrader.com/hn/c/434d8670747c41f1a1453ab7578ac30d.jpg',
        'https://images2.autotrader.com/hn/c/fbc353e4f4a548a5acbda14fc93c1ee1.jpg',
        'https://images2.autotrader.com/hn/c/82f19bc930b14214a0d1643c987b81b6.jpg',
        'https://images2.autotrader.com/hn/c/610fb979bbf546629ce16aafb2dd946c.jpg',
        'https://images2.autotrader.com/hn/c/a81f048484b64d439ee6d8eb7e55c2c4.jpg',
        'https://images2.autotrader.com/hn/c/33b23b2a032a45d6be7b9972bf6a1ad7.jpg',
        'https://images2.autotrader.com/hn/c/c93c12b9681448759282b8777dcb56f0.jpg',
        'https://images2.autotrader.com/hn/c/58d2658ec1bb458098c497560d7ccb33.jpg?ps=1.p1.4062194853.sWEnnz_kFl58I0arpR-zZMA5BhtvqEDtQIaEAWqvvFbdNhU_NQgc0sMHmWJGtwEgZ3kQGPF5p8bKjhB_9pB9BA',
        'https://images2.autotrader.com/hn/c/146d6a3a1c3c457095a1fbf6a9f059f1.jpg',
        'https://images2.autotrader.com/hn/c/2d6240bd19bc49b89df5613edd6d027a.jpg',
        'https://images2.autotrader.com/hn/c/69895865a1704e6e94dce0a5196cb721.jpg',
        'https://images2.autotrader.com/hn/c/8c34e2c8d9e947869e4d49e4673a4b9a.jpg',
        'https://images2.autotrader.com/hn/c/62d7b12e568443d2820170c8646b13ed.jpg',
        'https://images2.autotrader.com/hn/c/085084526805492baf4fd828e609ec13.jpg',
        'https://images2.autotrader.com/hn/c/8ea1e47fc18844fab673b2986564fd3c.jpg',
    ],
    'pickup_trucks': [
        'https://images2.autotrader.com/hn/c/a5914a4cae324ff1b2a68d25c608322e.jpg?ps=1.p1.4062194853.vt8DDc0iHKVnEgfGG9TicySyHydIPdg11d607mItobN2pJ2jcjqTEUPM38eLr9lSLq4Vfijmqo4M1yxHDL4cCg',
        'https://images2.autotrader.com/hn/c/79eee75e5f7f43d9ba08a5bd825b369d.jpg',
        'https://images2.autotrader.com/hn/c/c5f8350bb0e847f4a2838139afa80e89.jpg',
        'https://images2.autotrader.com/hn/c/cad88ea9132b44a7bdbc1f6f9f944b5a.jpg',
        'https://images2.autotrader.com/hn/c/05e56822c87141f2b5f961b1890c016c.jpg',
        'https://images2.autotrader.com/hn/c/77675616264c421c8f54e6c30ce22782.jpg',
        'https://images2.autotrader.com/hn/c/1735c8399c9a48c7b93bb6d837689390.jpg',
        'https://images2.autotrader.com/hn/c/99b97d8e0bfd4b9f8f53b3bbfb5c17b0.jpg',
        'https://images2.autotrader.com/hn/c/820f45e3f67e4d91a42e90e72903d086.jpg?ps=1.p1.3852081091.6DS-yHU-ehLfOqKIA8bEFrisso1cpJhgnov6UObQgFWkyCVGz_IvP3fQtZ4dJz0P1iKn-wTXzUzeu74TyQdsBA',
        'https://images2.autotrader.com/hn/c/97df57e109be40c28ed70d74c7b7f207.jpg',
        'https://images2.autotrader.com/hn/c/ce97aebfa07d4fdcb600ed5cedc460ef.jpg',
        'https://images2.autotrader.com/hn/c/c599eff38ed647e28004947dca523c9a.jpg',
        'https://images2.autotrader.com/hn/c/84e5e5eb966040389af8d7f94b03cb08.jpg',
        'https://images2.autotrader.com/hn/c/ac6b1bb09c7b46ee93a2948e10e4933c.jpg',
        'https://images2.autotrader.com/hn/c/f40f558d2c194419a84411441c29f64d.jpg',
        'https://images2.autotrader.com/hn/c/2d0d63f5f9ca4dfc947d328899e2aead.jpg',
        'https://images2.autotrader.com/hn/c/8cc171b0f4fc46e4b38e22530b58ec55.jpg',
        'https://images2.autotrader.com/hn/c/bb5607345972481586a2a5f1bb3ead9b.jpg?ps=1.p1.3852890695.9OnYWlrqPeZRkXSvenMyK4O9sh5tlxIT5g89MyNfZXF3mKQJ4t9YSl_MFNHpONSmFBo4UbmDy5x1Yq9Np-Y2Bw',
        'https://images2.autotrader.com/hn/c/eb10ca1882ca42e08272c0808b4068f5.jpg',
        'https://images2.autotrader.com/hn/c/61dd63133ee24a71a11e9c6479af3bc8.jpg',
        'https://images2.autotrader.com/hn/c/cf3dd1619b7143679108127f1c7c31d4.jpg',
        'https://images2.autotrader.com/hn/c/6faddb62f7b6464d8b91ed6b434ccb69.jpg',
        'https://images2.autotrader.com/hn/c/e0c0b5cd7c0a4f219a2bc34c23dfa7e8.jpg',
        'https://images2.autotrader.com/hn/c/68e7161d43824103b3c1090345fca6aa.jpg',
        'https://images2.autotrader.com/hn/c/9ec6fdd9c23a4f4aabde95a1832564ed.jpg',
        'https://images2.autotrader.com/hn/c/cef17f4cc67c446ea8ab39a5677f8ba4.jpg',
        'https://images2.autotrader.com/hn/c/3a63dd538aba4afb99a28d402779ab4f.jpg',
        'https://images2.autotrader.com/hn/c/f2d25eef0b894b60881463be8aa3c46c.jpg',
        'https://images2.autotrader.com/hn/c/4b7efd61246740579aaaae1263cff1fa.jpg',
        'https://images2.autotrader.com/hn/c/88d6f20fffd1451a9f0d4db773b8fed9.jpg?ps=1.p1.3073635077.ydJ16gzy2rMRfLctah_KgVFsE_8wEvN3FqGNM0j6SFAB27xN4qvhCkColxQGmIK51mqLBXimOFJ8Ezj3ykgmBQ',
        'https://images2.autotrader.com/hn/c/f7ca1fe4dad44e3cb8d75f16f4fa03d8.jpg',
        'https://images2.autotrader.com/hn/c/2ddf465180674659a3753edcd076b0be.jpg',
        'https://images2.autotrader.com/hn/c/f8fd28d26b574bbebb9631b166abf20c.jpg',
        'https://images2.autotrader.com/hn/c/91b247ea9baa4bbc92dc5d20386cecab.jpg',
        'https://images2.autotrader.com/hn/c/511fd09fab704926b52a68eff0cb7754.jpg',
        'https://images2.autotrader.com/hn/c/02d496ccb7ca4939a347f592e8daf59d.jpg',
        'https://images2.autotrader.com/hn/c/6542ef02187c4e9893024cec43632423.jpg',
        'https://images2.autotrader.com/hn/c/52e2a3b8adf840c184f521a360323e88.jpg',
    ],
    'sedans': [
        'https://images2.autotrader.com/ps-vehicle-media/50360ae0-a6f5-4751-8168-a8c8114dbc96.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/87b3d921-29c0-40fc-b10e-09fe2f55448d.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/aaeba790-02f9-4bb1-8cae-fef8ed46ca73.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/f033b3d0-bbae-4d6d-89c9-77a3262c13ee.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/97aa854b-f320-464b-9027-007da6c79125.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/3111ecf8-8baf-4d4e-9bf9-a789c3301f2b.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/b278e37c-5c85-46cb-b2d0-879e2f0b5f56.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/0f9a84fc-248e-4bcc-b621-fa05a5060e0d.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/4b9f20a2-498d-4c44-ad37-36d42bb33b48.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/e44b0d02-e98a-4575-82da-fe47207d1007.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/f18d5af4-d59e-4a2a-9c52-94118f15fae6.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/658eeabc-8f46-4723-9be3-085aa3035a75.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/c965384b-df43-4e6e-a554-cf95116eef32.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/b0639cc3-f19f-493b-a8e3-03061efe2fa1.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/a52177ff-dc04-410b-afc4-0f8a389657b3.jpeg',
        'https://images2.autotrader.com/hn/c/4ea86da8bfe948c3a19aa18eb0cff65c.jpg?ps=1.p1.4068383114.SW8gRJCw4C2YDilH0odPJgYr5dMwxIY8OcDmwUbNSfLrB9qrbkKbiNIbqazWe6Msp6Idr88VaBTkDDhXuVdMDg',
        'https://images2.autotrader.com/hn/c/94bc05b419fb420f89bb04c666e61af7.jpg',
        'https://images2.autotrader.com/hn/c/b7f3cb3705234e519158d4c103e2c0df.jpg',
        'https://images2.autotrader.com/hn/c/5ebfdb7bd0244c8fbabdaeee5cb30189.jpg',
        'https://images2.autotrader.com/hn/c/eebda61d4d9e4628aae2f76adff6827d.jpg',
        'https://images2.autotrader.com/hn/c/649b76fc037e44f19da4067209e57042.jpg',
        'https://images2.autotrader.com/hn/c/745b9a01acbd42eeb949584ab0c3778f.jpg',
        'https://images2.autotrader.com/hn/c/104186fa72b2463ca40308e54bbab7a3.jpg',
        'https://images2.autotrader.com/ps-vehicle-media/191ed9a1-52c7-4043-b03c-22a5d12f9a10.JPG',
        'https://images2.autotrader.com/ps-vehicle-media/8ae3232e-e987-4e6d-8000-b79858733bd0.JPG',
        'https://images2.autotrader.com/ps-vehicle-media/aaacfc6c-c880-4068-b8c5-b18d14f0e6eb.JPG',
        'https://images2.autotrader.com/ps-vehicle-media/20763474-cdc5-4f18-b1fe-d3a9a3ae6286.JPG',
        'https://images2.autotrader.com/ps-vehicle-media/9ff890cc-e607-43e1-b9c0-fd42c5d783ea.jpeg',
        'https://images2.autotrader.com/ps-vehicle-media/6daa37dc-e278-4c8c-b26b-97530228a83b.jpeg',
        'https://images2.autotrader.com/hn/c/03d39ce14a964740b3f484ffae376d93.jpg?ps=1.p1.4064147632.z0ZjEHvUfl7XNTHw0Nzt_rN1iyJk5aJNyB9V-QtJTbq9IZBCUD_H3s6XaaCd9WKAhFEn1JbM9EfB-kioaY7gAA',
        'https://images2.autotrader.com/hn/c/33d741cb42604379a84c84c1cda0ab64.jpg',
        'https://images2.autotrader.com/hn/c/e41363455d194f19960bae40426221e4.jpg',
        'https://images2.autotrader.com/hn/c/d0bae45480ce43e78c687f295432329d.jpg',
        'https://images2.autotrader.com/hn/c/b9171ed8990e4b91892aac04bd49d360.jpg',
        'https://images2.autotrader.com/hn/c/707ed85c291f4d9c8ef4a6962d1575ea.jpg',
        'https://images2.autotrader.com/hn/c/f9546fbd8bec4b67b7697153263055f4.jpg',
        'https://images2.autotrader.com/hn/c/e913a5e6e8944729a6ccfa58248d4992.jpg',
    ],
    'coupes': [
        'https://images2.autotrader.com/hn/c/401e1c89eb884bec8e863db9faae156e.jpg?ps=1.p1.2245449491.06TpMvW29uou-_wFPxYj2tIiHyYzHAE8sa9bewmrFb42eUdGGNnRRZcaeuT8b4plUbGyhtc1rVMKjTD4Bk7aAA',
        'https://images2.autotrader.com/hn/c/9b90e2475aed433490bc5ab9dc1f516b.jpg',
        'https://images2.autotrader.com/hn/c/ba9f693a561b47a48cf818a0e31d2a4d.jpg',
        'https://images2.autotrader.com/hn/c/78c8899a60454ef7ae288e0fce5b8ae6.jpg',
        'https://images2.autotrader.com/hn/c/46f701d4eeef4182a397784b0c5bdc6a.jpg',
        'https://images2.autotrader.com/hn/c/8c61adc79af64dc6ae171f26fab89fe1.jpg',
        'https://images2.autotrader.com/hn/c/7666bc98b9e54202affd36d940a37064.jpg',
        'https://images2.autotrader.com/hn/c/a26dba2f4f9a4b91a9f46d745fdec8e8.jpg',
        'https://images2.autotrader.com/hn/c/be80baf0d32d43bc81dd180459ac5f23.jpg?ps=1.p1.9549514975.9i8VN2thVA0Q3ws76raf3js9jwkctjgzPINIEkqjpZVAew_J2YgQMMxg6TK9LJN5WmHMVtqQ9SjKZb9YjhAqAw',
        'https://images2.autotrader.com/hn/c/c1025a649af14e6fa33060981486b122.jpg',
        'https://images2.autotrader.com/hn/c/da8b2fc808b442d98779549ca073388f.jpg',
        'https://images2.autotrader.com/hn/c/4b6aebaa6e9c4b5ca95dead95a22dc1f.jpg',
        'https://images2.autotrader.com/hn/c/e64d256f73664655baeed6dd5568a0f2.jpg',
        'https://images2.autotrader.com/hn/c/47d39139a2d74207ad9b3de7aeb53a20.jpg',
        'https://images2.autotrader.com/hn/c/848318d14a684861b7d78e96374b0545.jpg',
        'https://images2.autotrader.com/hn/c/50e9c41c38d84c9d8907c53284a887a4.jpg',
        'https://images2.autotrader.com/hn/c/07564a177acf4477b2b23c9cc1ff2617.jpg?ps=1.p1.2602208526.LsR0pAMiaFEgbfkMay9HjnklyZ8iyeUZilB6wMmjmB58G-gMzlRmk6Qv-QPFo-iMJGzcxMY3uFSfp4FAGG9JCw',
        'https://images2.autotrader.com/hn/c/fe9afd66bdb149a9b613c96388390e9e.jpg',
        'https://images2.autotrader.com/hn/c/2227b96757f8440a97f9c41b3891fff1.jpg',
        'https://images2.autotrader.com/hn/c/bc61e4fb90bf4bbf8b057a1b4806deae.jpg',
        'https://images2.autotrader.com/hn/c/32464dd228ba43df9427333819b87b5f.jpg',
        'https://images2.autotrader.com/hn/c/6681b6ccbe8543acb8cc84823b6940f0.jpg',
        'https://images2.autotrader.com/hn/c/c14f73bf92bb4cd888145ddd705d9b75.jpg',
        'https://images2.autotrader.com/hn/c/4d06b1bbff5342c39fba2a602bfcc206.jpg',
        'https://images2.autotrader.com/hn/c/5db8d82b906c4700bbd0c39560105e29.jpg?ps=1.p1.7606832047.mqkQgkawSuCgv6QOJMmvmJ9BSQNCl4lNB_fRKlmOp0JTa3GEOjubENezyh8wVKOhf_pe4Ky7CBtTsvbSZUhxBQ',
        'https://images2.autotrader.com/hn/c/9a642a5edec94505b2d3dbe45e66ae5e.jpg',
        'https://images2.autotrader.com/hn/c/1d7ba5649abf432b8574c87e8faeb8a1.jpg',
        'https://images2.autotrader.com/hn/c/f499725803224cebad9b813eb1132e76.jpg',
        'https://images2.autotrader.com/hn/c/ca4aa0e2617148f88448faed3dffafce.jpg',
        'https://images2.autotrader.com/hn/c/dbe6b82005e5479ea0824879f7d19cfc.jpg',
        'https://images2.autotrader.com/hn/c/65bda393f31d43b1a919d0e7a4600981.jpg',
        'https://images2.autotrader.com/hn/c/dcce312369fa451589f4de485a71d60d.jpg',
        'https://images2.autotrader.com/hn/c/f4fa225fba4c40958aabe967e9f0acd8.jpg',
        'https://images2.autotrader.com/hn/c/7d5e620c321e4ea4a5d5ee6cc4e53392.jpg?ps=1.p1.8054099348.pk64jcB7ahoAkPNKd7xbhgxhdZ1xgVBvA-n2aHlO4voZovYqMWs7wKd2YD7jfhN4VukqFR-Ft5f5dZ8NmYrgAg',
        'https://images2.autotrader.com/hn/c/eaad6d414aa34c65a35e9e79fccd6dc2.jpg',
        'https://images2.autotrader.com/hn/c/2a028cc9154a40abb6fb04675ff2bc06.jpg',
        'https://images2.autotrader.com/hn/c/a95ff34c84d945818b8eeb6335826c5f.jpg',
        'https://images2.autotrader.com/hn/c/3cd76e9f89f04fe7ac1cd6e50decc002.jpg',
        'https://images2.autotrader.com/hn/c/5929777905d449ac956ccd871bcab895.jpg',
    ],
    'vans': [
        'https://images2.autotrader.com/hn/c/27d1d7c447c74089aaf872a84551a1be.jpg?ps=1.p1.8014831913.32dorVeRTYZcKTJTlWAJmxykjY3pHwsD-6oGOtKr_1chRSuB6qd3lL_JruMqtQ73yuDi-IODZBswt1wu80i9BQ',
        'https://images2.autotrader.com/hn/c/9e81a63450934834828626bd78670018.jpg',
        'https://images2.autotrader.com/hn/c/f88c1c82018940c8bcddb967eb9ccf4f.jpg',
        'https://images2.autotrader.com/hn/c/fe33ca9713d74a0ebf94e5d540ddc9c5.jpg',
        'https://images2.autotrader.com/hn/c/2b2ca13c433f495290a51d5b4750827c.jpg',
        'https://images2.autotrader.com/hn/c/e5c09eb566d04437bd73a9a51a934fd6.jpg',
        'https://images2.autotrader.com/hn/c/a54c3bb4f5b4426f897ed51fa3ce80a3.jpg',
        'https://images2.autotrader.com/hn/c/9135dccc91d24e1586a437cc79cb65a3.jpg',
        'https://images2.autotrader.com/hn/c/c58ee02eef874bfd98568c108a612f0e.jpg',
        'https://images2.autotrader.com/hn/c/680d085a61ca402e88512da09c9bc54a.jpg',
    ],
}
OUTPUT = ROOT / 'outputs/shadow-training'
FLUX_PYTHON = ROOT / '.venv-flux/bin/python'
MAX_BYTES = 40 * 1024 * 1024


def sources(groups):
    rows = []
    for body, urls in groups.items():
        if not isinstance(urls, list):
            raise ValueError(f'Expected a list of image links for {body}')
        for url in urls:
            if not isinstance(url, str) or urlsplit(url).scheme != 'https' or not urlsplit(url).hostname:
                raise ValueError(f'Invalid image URL in {body}')
            n = len(rows)
            rows.append(dict(id=f'{n+1:03d}', body_type=body, url=url, seed=42+2*n))
    if not rows or len({r['url'] for r in rows}) != len(rows):
        raise ValueError('Expected a nonempty list of unique image URLs')
    return rows


def jpeg_bytes(data):
    """Keep ordinary JPEGs byte-for-byte. Normalize only when orientation or format requires it."""
    with Image.open(io.BytesIO(data)) as src:
        if min(src.size) < 64 or src.width * src.height > 50_000_000:
            raise ValueError(f'Unsupported image dimensions {src.size}')
        src.load()
        if src.format == 'JPEG' and src.mode == 'RGB' and src.getexif().get(274, 1) == 1:
            return data
        buffer = io.BytesIO()
        ImageOps.exif_transpose(src).convert('RGB').save(buffer, 'JPEG', quality=100, subsampling=0)
        return buffer.getvalue()


def download(out, row):
    key = row['id']
    jpg = out/'original'/f'{key}.jpg'
    item = out/'work'/key
    item.mkdir(exist_ok=True)
    checksum = item/'source.sha256'
    if jpg.exists() and checksum.exists():
        if hashlib.sha256(jpg.read_bytes()).hexdigest() == checksum.read_text():
            return
    for attempt in range(3):
        try:
            with urlopen(row['url'], timeout=30) as response:
                data = response.read(MAX_BYTES+1)
            if len(data) > MAX_BYTES:
                raise ValueError('Image exceeds 40 MiB')
            jpeg = jpeg_bytes(data)
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    digest = hashlib.sha256(jpeg).hexdigest()
    if checksum.exists() and digest != checksum.read_text():
        raise ValueError('Source changed since the previous run. Use a fresh --out directory.')
    tmp = jpg.with_suffix('.part')
    tmp.write_bytes(jpeg)
    tmp.replace(jpg)
    checksum.write_text(digest)


def download_all(out, rows):
    print(f'Downloading or verifying {len(rows)} originals', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(download, out, row): row for row in rows}
        for i, job in enumerate(as_completed(jobs), 1):
            row = jobs[job]
            try:
                job.result()
                row['status'] = 'downloaded'
            except Exception as error:
                row.update(status='failed', error=str(error))
                print(f"Download {row['id']} failed — {error}", flush=True)
            if i % 10 == 0 or i == len(rows):
                print(f'Downloads checked {i}/{len(rows)}', flush=True)


def staged(item, report, *images):
    return ((item/report).is_file() and read_json(item/report).get('status') == 'ok'
            and all((item/p).is_file() for p in images))


def stage(out, row):
    key = row['id']
    item = out/'work'/key
    jpg = out/'original'/f'{key}.jpg'
    with Image.open(jpg) as source:
        original = source.convert('RGB')
    if not (item/'00-original.png').exists():
        save_image(original, item/'00-original.png')
    if not staged(item, 'flux-report.json', '03-scene.png', '04-removal-candidate.png'):
        reference, coords = reference_image(original, 768)
        save_image(reference, item/'02-flux-reference.png')
        write_json(item/'coordinates.json', coords)
        return 'generate'
    if not (staged(item, 'original-segmentation.json', '01-original-mask.png')
            and staged(item, 'scene-segmentation.json', '03-generated-vehicle-mask.png')):
        return 'segment'
    return 'ready'


@contextmanager
def gpu():
    """Use an existing local service or reserve the GPU like vast/test-startup.sh."""
    from resident import DIRECTORY, request
    from run import run_workers
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        resident = False
        try:
            for path in (ROOT/'.cache/vehicle-service.lock', DIRECTORY/'service.lock'):
                handle = stack.enter_context(path.open('a'))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            resident = True
        # End the handled lock exception before invoking the resident. Otherwise
        # a GPU error also prints a misleading "resource temporarily unavailable".
        if resident:
            if not (DIRECTORY/'service.sock').is_socket():
                raise RuntimeError('Vast startup or another job is active. Check /workspace/vehicle-startup.log and rerun.')
            config = request({'command': 'status'})['config']
            if (config['original_seg_model'], config['generated_seg_model'], config['seg_device']) != (
                    'birefnet-general', 'u2net', 'cuda'):
                raise RuntimeError('Resident GPU must use birefnet-general for originals and u2net for generated cars.')
            print('Using the local resident GPU service', flush=True)
            yield config['cpu_threads'], lambda path: request({'command': 'prepare', 'manifest': str(path)})
        else:
            print('Using standalone GPU workers', flush=True)
            yield 4, lambda path: run_workers(path, FLUX_PYTHON)


def progress(folder, cases, stop):
    while not stop.wait(15):
        for label, filename in [('FLUX', 'flux-report.json'), ('BiRefNet', 'original-segmentation.json'),
                                ('U2Net', 'scene-segmentation.json')]:
            count = sum((folder/c['folder']/filename).is_file() for c in cases)
            if count < len(cases):
                print(f'{label} reports {count}/{len(cases)}', flush=True)
                break


def process(out, rows, prompt):
    batches = {'segment': [], 'generate': []}
    for row in rows:
        if row['status'] != 'downloaded':
            continue
        task = stage(out, row)
        if task != 'ready':
            key = row['id']
            batches[task].append(dict(name=key+'.jpg', folder=key, seed=row['seed']))
    print(f"New FLUX pairs {len(batches['generate'])}, segmentation-only retries {len(batches['segment'])}", flush=True)
    if not any(batches.values()):
        return
    work = out/'work'
    with gpu() as (threads, launch):
        for task, cases in batches.items():
            if not cases:
                continue
            manifest = work/f'{task}.json'
            write_json(manifest, dict(scene=prompt, seed=42, flux_size=768, flux_offload=False,
                       cpu_threads=threads, seg_device='cuda', original_seg_model='birefnet-general',
                       generated_seg_model='u2net', reuse_run=str(work) if task=='segment' else None,
                       cases=cases))
            stop = threading.Event()
            monitor = threading.Thread(target=progress, args=(work, cases, stop), daemon=True)
            monitor.start()
            try:
                launch(manifest)
            finally:
                stop.set()
                monitor.join()


def paths(out, key):
    return (out/'original'/f'{key}.jpg', out/'cutouts'/f'{key}.png', out/'backgrounds'/f'{key}.jpg')


def export_example(out, row):
    from run import prepare_composite
    key = row['id']
    item = out/'work'/key
    jpg, cutout, background = paths(out, key)
    original, alpha, scene, generated, plate = prepare_composite(item, .5)
    with Image.open(jpg) as src:
        if not np.array_equal(original, np.asarray(src.convert('RGB'))):
            raise ValueError('Original does not match worker input')
    if not (original.shape == scene.shape == plate.shape == (*alpha.shape, 3) and generated.shape == alpha.shape):
        raise ValueError('Image dimensions differ')
    if alpha.min() != 0 or alpha.max() != 255 or generated.max() <= 127:
        raise ValueError('Empty or unusable segmentation')
    if np.array_equal(plate[generated > 127], scene[generated > 127]):
        raise ValueError('FLUX left the entire generated vehicle unchanged')

    # Avoid leaking the old pavement when a training loader ignores alpha.
    rgba = np.dstack([original, alpha])
    rgba[alpha == 0, :3] = 0
    save_image(Image.fromarray(rgba), cutout)
    tmp = background.with_suffix('.part')
    Image.fromarray(plate).save(tmp, 'JPEG', quality=97, subsampling=0)
    tmp.replace(background)
    with Image.open(cutout) as fg, Image.open(background) as bg:
        bg.load()
        if bg.size != fg.size or fg.mode != 'RGBA' or not np.array_equal(np.asarray(fg), rgba):
            raise ValueError('Export verification failed')
        row.update(width=fg.width, height=fg.height, status='ok')


def review_sheets(out, complete):
    """Small numbered sheets outside the ZIP for spotting bad masks or remnants."""
    folder = out/'review'
    folder.mkdir(exist_ok=True)
    for start in range(0, len(complete), 10):
        page = complete[start:start+10]
        sheet = Image.new('RGB', (1080, 262*len(page)), '#eff2f6')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(page):
            for j, path in enumerate(paths(out, row['id'])):
                x, y = 360*j, 262*i
                label = f"{row['id']}  {row['body_type']}  /  {path.parent.name}"
                draw.text((x+6, y+4), label, fill='#193050')
                with Image.open(path) as photo:
                    photo.thumbnail((356, 236))
                    pos = x+(360-photo.width)//2, y+22+(236-photo.height)//2
                    sheet.paste(photo, pos, photo if photo.mode == 'RGBA' else None)
        sheet.save(folder/(page[0]['id']+'.jpg'), quality=91)


def archive(out, rows, preview):
    complete = [r for r in rows if r['status'] == 'ok']
    if not complete:
        raise RuntimeError(f"No complete examples. Check {out/'index.csv'}")
    suffix = '-preview' if preview else ''
    if len(complete) != len(rows):
        suffix += '-partial'
    target = out/f'vehicles{suffix}.zip'
    tmp = target.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp, 'w') as bundle:
        for row in complete:
            for path in paths(out, row['id']):
                bundle.write(path, path.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as bundle:
        if len(bundle.namelist()) != 3*len(complete) or bundle.testzip() is not None:
            raise RuntimeError('ZIP verification failed')
    tmp.replace(target)
    print(f"Verified {len(complete)}/{len(rows)} examples, {3*len(complete)} files. ZIP saved to {target}", flush=True)
    review_sheets(out, complete)
    print(f"Inspect the cutouts and empty backgrounds in {out/'review'} before training.", flush=True)


def index(out, rows):
    with (out/'index.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'body_type', 'status', 'width', 'height', 'seed', 'url', 'error'])
        writer.writeheader()
        writer.writerows(rows)


def prepare(out, groups, prompt, limit=0):
    all_rows = sources(groups)
    rows = all_rows[:limit] if limit else all_rows
    job = dict(links=all_rows, prompt=prompt, model_revision=MODEL_REV)
    config = out/'dataset.json'
    if config.exists() and read_json(config) != job:
        raise ValueError('Links, prompt or model changed. Pick a new --out directory to avoid mixing examples.')
    if not config.exists():
        if any((out/name).exists() for name in ('original','work','cutouts','backgrounds','vehicles.zip')):
            raise ValueError('Unrecognized existing dataset. Choose a fresh --out directory.')
        write_json(config, job)
    for name in ('original','work','cutouts','backgrounds'):
        (out/name).mkdir(exist_ok=True)
    print(f"{len(rows)} of {len(all_rows)} URLs. Workspace {out}", flush=True)
    download_all(out, rows)
    index(out, rows)
    process(out, rows, prompt)
    for row in rows:
        if row['status'] != 'downloaded':
            continue
        try:
            export_example(out, row)
        except Exception as error:
            row.update(status='failed', error=str(error))
            print(f"Export {row['id']} failed — {error}", flush=True)
    index(out, rows)
    archive(out, rows, len(rows) < len(all_rows))
    failures = [r['id'] for r in rows if r['status'] == 'failed']
    if failures:
        print(f"Failed IDs {', '.join(failures)}. See {out/'index.csv'} and rerun to retry.", file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT, help='Working directory, reused on retry')
    parser.add_argument('--prompt', default='', help='Optional FLUX background description')
    parser.add_argument('--limit', type=int, default=0, help='Preview the first N links, then omit to finish')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('Limit must be nonnegative')
    if sys.platform != 'linux':
        parser.error('Run this command on the Vast Linux instance. No images were downloaded.')
    if not FLUX_PYTHON.is_file() or not (CACHE/'ready.json').is_file():
        parser.error('Wait for Vast startup or run bash shadow-lab/flux_gps/setup.sh first.')
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with (out/'.prepare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A dataset job is already running here')
        try:
            return prepare(out, IMAGES_BY_BODY_TYPE, args.prompt.strip() or DEFAULT_SCENE, args.limit)
        finally:
            print(f'Elapsed time {time.monotonic()-start:.1f}s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
