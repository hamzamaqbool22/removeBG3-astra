from common import CACHE, MODEL_ID, MODEL_REV, write_json
from huggingface_hub import snapshot_download

if __name__ == '__main__':
    snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=CACHE,
                      allow_patterns=['model_index.json', 'scheduler/*', 'tokenizer/*',
                                      'text_encoder/*', 'transformer/*', 'vae/*', 'LICENSE*'])
    write_json(CACHE/'ready.json', {'model': MODEL_ID, 'revision': MODEL_REV})
    print('Flux model ready:', CACHE)
