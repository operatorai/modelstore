#    Copyright 2020 Neal Lathia
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
import os
import shutil
from functools import partial
from pathlib import Path
from typing import Any

from modelstore.metadata import metadata
from modelstore.metadata.model.model_type import _MODEL_TYPE_FILE, ModelType
from modelstore.models.model_manager import ModelManager
from modelstore.storage.storage import CloudStorage


class ModelFileManager(ModelManager):
    """
    Upload model files that have already been persisted to disk
    to the model store. This approach is intended for usage with
    any ML framework that is not (yet) supported by modelstore
    """

    NAME = "model_file"

    def __init__(self, storage: CloudStorage = None):
        super().__init__(self.NAME, storage)

    def required_dependencies(self) -> list:
        # The model manager does not depend on anything
        return []

    def optional_dependencies(self) -> list:
        return [
            "pip",
            "setuptools",
            "pickle",
            "joblib",
        ]

    def matches_with(self, **kwargs) -> bool:
        return bool(_model_paths(kwargs.get("model")))

    def _get_functions(self, **kwargs) -> list:
        """
        Return one function per model file to copy it to the tmp_dir.
        """
        paths = _model_paths(kwargs.get("model"))
        if not paths:
            raise TypeError(
                "model must be a file path or a non-empty list or tuple of file "
                "paths with distinct, non-reserved names"
            )
        return [partial(copy_file, source=path) for path in paths]

    def _required_kwargs(self) -> list:
        return ["model"]

    def model_info(self, **kwargs) -> ModelType:
        return ModelType.generate(library=self.ml_library)

    def load(self, model_path: str, meta_data: metadata.Summary) -> Any:
        """
        If a model was saved to disk and uploaded with this manager,
        then we can't load it back into memory because we don't know
        how to!
        """
        raise ValueError("cannot load model_file models into memory")


def _model_paths(model) -> list:
    """Return the source paths if they can be copied into one archive."""
    is_collection = isinstance(model, (list, tuple))
    paths = list(model) if is_collection else [model]
    if not all(
        isinstance(path, (str, Path)) and os.path.isfile(path) for path in paths
    ):
        return []
    if is_collection:
        # The archive stores model files by basename alongside its metadata.
        names = {os.path.basename(path).casefold() for path in paths}
        reserved = {_MODEL_TYPE_FILE, "artifacts.tar.gz", "extras"}
        if len(names) != len(paths) or names & reserved:
            return []
    return paths


def copy_file(tmp_dir, source) -> str:
    """Copies a file from source to tmp_dir with the
    same file name"""
    destination = os.path.join(
        tmp_dir,
        os.path.split(source)[1],
    )
    shutil.copy2(str(source), str(destination))
    return destination
