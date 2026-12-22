"""Adapter for the existing pipeline: no GPU models loaded in the client."""
from resident import request

class RemoteGPSRunner:
    load_seconds=0.0
    def run(self,input_folder,output_folder,samples=1,steps=50,seed=42,geometry_mode='zero'):
        if geometry_mode!='zero': raise ValueError('Persistent GPS requires zero geometry')
        return request(dict(command='gps',input=str(input_folder),output=str(output_folder),
                            samples=samples,steps=steps,seed=seed))
