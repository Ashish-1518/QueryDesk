from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_current_user
from ..models.schemas import RecommendLawyerRequest, RecommendLawyerResponse
from ..services.lawyer import recommend_lawyers

router = APIRouter(tags=["lawyer"])


@router.post("/recommend-lawyer", response_model=RecommendLawyerResponse)
async def recommend_lawyer_endpoint(
    payload: RecommendLawyerRequest,
    user: dict = Depends(get_current_user),
):
    """
    Calls the Apify Actor to scrape LawRato for lawyers in the given city,
    then filters the results by practice_area in Python.

    The actor call runs synchronously in a thread pool (asyncio.to_thread) to
    avoid blocking the FastAPI event loop. Expect 10–30 seconds of latency.
    """
    try:
        lawyers = await recommend_lawyers(
            city=payload.city,
            practice_area=payload.practice_area,
            max_items=payload.max_items,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return RecommendLawyerResponse(
        city=payload.city,
        practice_area=payload.practice_area,
        lawyers=lawyers,
        total_found=len(lawyers),
    )
