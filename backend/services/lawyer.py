import asyncio

from apify_client import ApifyClient

from ..config import settings
from ..models.schemas import LawyerResult

ACTOR_ID = "fanndev/lawrato-lawyer-directory-scraper"


def _run_actor_sync(city: str, max_items: int) -> list[dict]:
    """
    Blocking Apify actor call — always invoked via asyncio.to_thread to
    avoid blocking the FastAPI event loop.

    IMPORTANT: The actor does NOT support a `practice_area` input parameter.
    Only `city` and `maxItems` are passed. Practice-area filtering is done
    in Python after the dataset is fetched (see recommend_lawyers below).
    maxItems defaults to 50 so there are enough raw results to filter from.

    Dataset ID extraction is compatible with apify-client v1 (returns a dict)
    and apify-client v2 (returns an object with snake_case attributes).
    """
    client = ApifyClient(settings.apify_api_token)
    run = client.actor(ACTOR_ID).call(
        run_input={
            "mode": "directory",
            "city": city,
            "maxItems": max_items,
        }
    )

    # Compatibility shim for apify-client v1 (dict) vs v2 (object)
    dataset_id = (
        run.get("defaultDatasetId")
        if isinstance(run, dict)
        else getattr(run, "default_dataset_id", None)
    )
    if not dataset_id:
        raise RuntimeError(
            "Apify actor run did not return a dataset ID. "
            "Check your APIFY_API_TOKEN and actor availability."
        )

    return list(client.dataset(dataset_id).iterate_items())


async def recommend_lawyers(
    city: str,
    practice_area: str,
    max_items: int,
) -> list[LawyerResult]:
    """
    Fetch lawyers from Apify (city-scoped), then filter client-side by
    practice_area (case-insensitive substring match against each lawyer's
    practiceAreas list).
    """
    raw_items = await asyncio.to_thread(_run_actor_sync, city, max_items)

    results: list[LawyerResult] = []
    for item in raw_items:
        areas: list[str] = item.get("practiceAreas") or []
        # Client-side filter: include only lawyers whose areas contain the requested one
        if practice_area.lower() not in [a.lower() for a in areas]:
            continue
        results.append(
            LawyerResult(
                name=item.get("name", "Unknown"),
                experience_years=item.get("experienceYears"),
                practice_areas=areas,
                rating=item.get("rating"),
                profile_url=item.get("profileUrl"),
            )
        )

    return results
