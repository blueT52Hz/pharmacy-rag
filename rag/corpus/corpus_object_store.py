"""Bucket MinIO chứa corpus: backend ghi bản export, RAG ghi manifest và diff."""
import json
import re
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from rag.config import S3_ACCESS_KEY, S3_BUCKET, S3_ENDPOINT, S3_REGION, S3_SECRET_KEY

LATEST_EXPORT_KEY = "corpus/latest-export.json"
VERSION_PATTERN = r"^\d{8}-\d{6}$"
_NOT_FOUND = {"NoSuchKey", "404", "NotFound"}


def export_key(version: str, name: str) -> str:
    return f"corpus/{version}/{name}"


class CorpusObjectStore:
    def __init__(self, bucket: str = S3_BUCKET):
        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT or None,
            aws_access_key_id=S3_ACCESS_KEY or None,
            aws_secret_access_key=S3_SECRET_KEY or None,
            region_name=S3_REGION,
            config=Config(
                s3={"addressing_style": "path"},
                connect_timeout=10,
                read_timeout=60,
                # Giống backend và OCR: không phải kho S3 nào cũng hiểu checksum mặc định mới.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def get_json(self, key: str) -> dict | None:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as error:
            if error.response["Error"]["Code"] in _NOT_FOUND:
                return None
            raise
        return json.loads(body)

    def put_json(self, key: str, value: dict) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=json.dumps(value, ensure_ascii=False).encode(),
            ContentType="application/json",
        )

    def download(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(dest))

    def upload_file(self, key: str, src: Path, content_type: str) -> None:
        self.client.upload_file(str(src), self.bucket, key, ExtraArgs={"ContentType": content_type})

    def list_versions(self) -> list[str]:
        versions: list[str] = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix="corpus/", Delimiter="/"
        )
        for page in pages:
            for prefix in page.get("CommonPrefixes", []):
                name = prefix["Prefix"].removeprefix("corpus/").rstrip("/")
                if re.match(VERSION_PATTERN, name):
                    versions.append(name)
        return sorted(versions)

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] in _NOT_FOUND:
                return False
            raise
        return True

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)
