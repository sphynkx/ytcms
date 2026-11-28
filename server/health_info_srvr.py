import json
import os
import time
import socket

from proto import info_pb2, info_pb2_grpc
from config import get_settings
from provider.diarization_prv import diarization_available, diarization_models


_START_TS = time.time()


class InfoService(info_pb2_grpc.InfoServicer):
    def All(self, request: info_pb2.InfoRequest, context) -> info_pb2.InfoResponse:
        host = socket.gethostname()
        uptime = int(time.time() - _START_TS)

        # Capabilities for the app / ytadmin: "diarization" = "1" if speaker labelling can be requested
        dz_ok, dz_why = diarization_available()
        st = get_settings()
        models, default_model = diarization_models() if dz_ok else ([], "")

        return info_pb2.InfoResponse(
            app_name="ytcms",
            instance_id=os.getenv("YTCMS_INSTANCE_ID", ""),
            host=host,
            version=os.getenv("YTCMS_VERSION", ""),
            uptime=uptime,
            labels={
                "diarization": "1" if dz_ok else "0",
                "diarization_info": dz_why,
                # embedding models the application may choose from (JSON list) and the default one
                "diarization_models": json.dumps(models, ensure_ascii=False, separators=(",", ":")),
                "diarization_default_model": default_model,
                # shown by the app on the captions page
                "model": st.model,
                "device": st.device,
                "compute_type": st.compute_type,
            },
            metrics={},
            build_hash=os.getenv("YTCMS_BUILD_HASH", ""),
            build_time=os.getenv("YTCMS_BUILD_TIME", ""),
        )