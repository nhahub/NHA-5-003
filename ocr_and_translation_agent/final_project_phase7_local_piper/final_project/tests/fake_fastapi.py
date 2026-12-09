"""TEST-ONLY minimal stand-ins for fastapi / pydantic, used when those packages are not installed, so the route
WIRING (which handler is bound to which path, how results map to responses) can still be exercised.
This is NOT FastAPI: validation, serialization, OpenAPI generation and real HTTP behaviour are only verified by the
tests that need the real packages (skipped when they are missing)."""
from __future__ import annotations

import sys
import types
from unittest import mock


class HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        self.status_code, self.detail = status_code, detail


class Response:
    def __init__(self, content=None, media_type=None, headers=None, status_code=200):
        self.content, self.media_type, self.headers, self.status_code = content, media_type, headers or {}, status_code


class JSONResponse(Response):
    def __init__(self, content=None, status_code=200, headers=None):
        super().__init__(content, "application/json", headers, status_code)


class FileResponse(Response):
    def __init__(self, path, media_type=None, headers=None):
        super().__init__(path, media_type, headers)
        self.path = path


class UploadFile:
    def __init__(self, file, filename, content_type=None):
        self.file, self.filename, self.content_type = file, filename, content_type


class RequestValidationError(Exception):
    pass


class _Routes:
    def __init__(self, prefix=""):
        self.prefix, self.routes, self.methods, self.kwargs = prefix, {}, {}, {}

    def _add(self, method, path, **kw):
        def deco(fn):
            self.routes[self.prefix + path] = fn
            self.methods[self.prefix + path] = method
            self.kwargs[self.prefix + path] = kw
            return fn
        return deco

    def post(self, path, **kw):
        return self._add("POST", path, **kw)

    def get(self, path, **kw):
        return self._add("GET", path, **kw)


class APIRouter(_Routes):
    def __init__(self, prefix="", **kw):
        super().__init__(prefix)


class FastAPI(_Routes):
    def __init__(self, **kw):
        super().__init__("")
        self.middleware, self.handlers = [], {}

    def add_middleware(self, cls, **kw):
        self.middleware.append(kw)

    def include_router(self, router):
        self.routes.update(router.routes)
        self.methods.update(router.methods)

    def exception_handler(self, exc):
        def deco(fn):
            self.handlers[exc] = fn
            return fn
        return deco


class BaseModel:
    def __init__(self, **kw):
        for key, value in kw.items():
            setattr(self, key, value)


def _field(default=None, *args, **kw):
    return None if default is ... else default


def _default_param(default=None, *args, **kw):
    return None if default is ... else default


def stub_modules():
    fastapi = types.ModuleType("fastapi")
    fastapi.FastAPI, fastapi.APIRouter, fastapi.HTTPException = FastAPI, APIRouter, HTTPException
    fastapi.Response, fastapi.UploadFile, fastapi.File, fastapi.Form = Response, UploadFile, _default_param, _default_param
    middleware = types.ModuleType("fastapi.middleware")
    cors = types.ModuleType("fastapi.middleware.cors")
    cors.CORSMiddleware = type("CORSMiddleware", (), {})
    exceptions = types.ModuleType("fastapi.exceptions")
    exceptions.RequestValidationError = RequestValidationError
    responses = types.ModuleType("fastapi.responses")
    responses.JSONResponse, responses.FileResponse = JSONResponse, FileResponse
    pydantic = types.ModuleType("pydantic")
    pydantic.BaseModel, pydantic.Field, pydantic.ConfigDict = BaseModel, _field, lambda **kw: dict(kw)
    return {"fastapi": fastapi, "fastapi.middleware": middleware, "fastapi.middleware.cors": cors,
            "fastapi.exceptions": exceptions, "fastapi.responses": responses, "pydantic": pydantic}


FRESH_MODULES = ("translation.main", "app.api.legacy", "app.api.main", "app.api.schemas")


class StubbedFastApi:
    """Context-manager style helper: patch sys.modules and drop modules that import fastapi/pydantic."""

    def start(self):
        self.patcher = mock.patch.dict(sys.modules, stub_modules())
        self.patcher.start()
        for name in FRESH_MODULES:
            sys.modules.pop(name, None)

    def stop(self):
        for name in FRESH_MODULES:
            sys.modules.pop(name, None)
        self.patcher.stop()
