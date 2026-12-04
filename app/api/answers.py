from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.auth import current_user
from app.api.documents import document_http_error
from app.core.request_journal import remember_ask_result
from app.services.answers import answer_collection
from app.services.documents import DocumentError


router = APIRouter(prefix="/collections/{collection_id}", tags=["answers"])


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=1, ge=1, le=10, strict=True)


@router.post("/ask")
def ask(collection_id: str, body: QuestionRequest, request: Request, user: dict = Depends(current_user)):
    try:
        result = answer_collection(
            user, collection_id, body.question, body.top_k,
            timings=getattr(request.state, "ask_timings", None),
        )
    except DocumentError as error:
        raise document_http_error(error) from error
    remember_ask_result(request.state, result)
    return result
