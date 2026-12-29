import pytest
from pydantic import ValidationError

from orchestration.api import VerificationRequest


@pytest.mark.parametrize("value", ["", "   ", "\n\t"])
def test_empty_or_whitespace_claim_is_rejected(value):
    with pytest.raises(ValidationError):
        VerificationRequest(user_query=value)


def test_claim_is_trimmed():
    assert VerificationRequest(user_query="  Java was released in 1995.  ").user_query == "Java was released in 1995."
