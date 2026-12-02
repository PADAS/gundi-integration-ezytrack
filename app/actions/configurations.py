import pydantic

from app.actions.core import AuthActionConfiguration, ExecutableActionMixin, PullActionConfiguration
from app.services.utils import FieldWithUIOptions, GlobalUISchemaOptions, UIOptions


class EzytrackAuthConfig(AuthActionConfiguration, ExecutableActionMixin):
    """Sign-in details for the Ezypro user that Gundi uses to read your vehicles."""

    email: str = FieldWithUIOptions(
        ...,
        title="Email",
        description=(
            "Email of the Ezypro user set aside for this integration. "
            "Use a user that nobody signs in with on the Ezypro website, because each "
            "new sign-in replaces the key Gundi uses."
        ),
    )
    password: pydantic.SecretStr = FieldWithUIOptions(
        ...,
        title="Password",
        description="Password of that Ezypro user. Two-factor sign-in must be turned off for this user.",
        format="password",
    )
    organisation_name: str = FieldWithUIOptions(
        "",
        title="Organisation name",
        description=(
            "Your organisation name exactly as it appears in Ezypro. "
            "Leave it empty to use the organisation the user signs in to."
        ),
    )

    ui_global_options = GlobalUISchemaOptions(
        order=["email", "password", "organisation_name"],
    )


class PullObservationsConfig(PullActionConfiguration):
    """Settings for getting vehicle positions from Ezypro."""

    lookback_days: int = FieldWithUIOptions(
        7,
        ge=1,
        le=30,
        title="Days of history on the first run",
        description=(
            "How many days of past positions to get the first time this runs, "
            "or for a vehicle Gundi hasn't seen before. After that, only new positions are fetched."
        ),
        ui_options=UIOptions(widget="range"),
    )

    ui_global_options = GlobalUISchemaOptions(
        order=["lookback_days", "run_on_schedule"],
    )
