"""HTTP routes (docs/gui-api-contract.md). All paths are indices, never file names."""

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from chasm.gui.session import SaveData, SaveItem, Session


class _Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class NextRequest(_Model):
    from_: int | None = Field(default=None, alias="from")


class PreviousRequest(_Model):
    from_: int = Field(alias="from")


class IdsRequest(_Model):
    ids: list[str]


class AnnotationIn(_Model):
    mask_id: str
    confidence: Literal["1", "2", "3", "4"]
    id: str
    polarity: Literal["+", "-"]
    flagged: bool = False


class SaveRequest(_Model):
    annotations: list[AnnotationIn]
    true_chs: int
    no_ch: bool = False
    quality: Literal["Good", "Bad"] = "Good"
    elapsed_seconds: float = 0.0


def build_router(session: Session) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/session")
    def get_session() -> dict[str, Any]:
        return session.info()

    @router.post("/session/next")
    def next_drawing(body: NextRequest) -> dict[str, Any]:
        state = session.next(body.from_)
        if state is None:
            return {"finished": True}
        return {"drawing": session.payload(state)}

    @router.post("/session/previous")
    def previous_drawing(body: PreviousRequest) -> dict[str, Any]:
        return {"drawing": session.payload(session.previous(body.from_))}

    @router.get("/drawings/{index}")
    def get_drawing(index: int) -> dict[str, Any]:
        return {"drawing": session.payload(session.open(index))}

    @router.get("/drawings/{index}/image")
    def get_image(index: int) -> Response:
        return Response(
            session.image(index),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/drawings/{index}/merge")
    def merge(index: int, body: IdsRequest) -> dict[str, Any]:
        return {"mask": session.merge(index, body.ids)}

    @router.post("/drawings/{index}/subtract")
    def subtract(index: int, body: IdsRequest) -> dict[str, Any]:
        return {"mask": session.subtract(index, body.ids)}

    @router.post("/drawings/{index}/save")
    def save(index: int, body: SaveRequest) -> dict[str, Any]:
        return session.save(
            index,
            SaveData(
                [
                    SaveItem(a.mask_id, a.confidence, a.id, a.polarity, a.flagged)
                    for a in body.annotations
                ],
                body.true_chs,
                body.no_ch,
                body.quality,
                body.elapsed_seconds,
            ),
        )

    return router
