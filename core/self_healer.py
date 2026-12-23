"""Universal 3-Retry Self-Healing Auto-Debug Loop.

Shared across Blender (`bpy`), Manim (`manim`), and Remotion (`npx remotion render`).
When a subprocess fails (or produces an empty/missing output), stderr/traceback
is fed back to the LLM router to patch the generated source file automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from core.llm_client import LLMRouter
from core.memory_utils import LogFn, SubprocessResult, run_isolated_subprocess


@dataclass
class HealResult:
    success: bool
    output_path: Optional[Path]
    code_path: Path
    attempts: int
    final_code: str
    error_history: List[str] = field(default_factory=list)


class SelfHealingExecutor:
    """Runs generated code inside an isolated subprocess and auto-patches errors."""

    def __init__(
        self,
        engine_name: str,
        language: str,
        system_prompt: str,
        llm_router: Optional[LLMRouter] = None,
        max_retries: int = 3,
    ) -> None:
        self.engine_name = engine_name
        self.language = language
        self.system_prompt = system_prompt
        self.llm = llm_router or LLMRouter()
        self.max_retries = max_retries

    def execute(
        self,
        user_prompt: str,
        initial_code: str,
        code_path: Path,
        output_path: Path,
        build_command: Callable[[Path, Path], Sequence[str]],
        cwd: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        timeout: int = 600,
        validate_code: Optional[Callable[[str], Optional[str]]] = None,
        write_code: Optional[Callable[[Path, str], None]] = None,
        log_callback: Optional[LogFn] = None,
        extra_fix_rules: str = "",
    ) -> HealResult:
        """Execute up to `1 + max_retries` attempts (initial + 3 auto-debug patches)."""
        current_code = initial_code
        error_history: List[str] = []
        total_attempts = 1 + self.max_retries

        def log(msg: str) -> None:
            if log_callback:
                log_callback(msg)

        for attempt in range(1, total_attempts + 1):
            log(f"[self-heal:{self.engine_name}] Attempt {attempt}/{total_attempts}")

            # Optional fast static validation before spinning up heavy subprocess
            if validate_code is not None:
                validation_error = validate_code(current_code)
                if validation_error:
                    log(f"[self-heal:{self.engine_name}] Pre-flight validation failed: {validation_error}")
                    error_history.append(f"Attempt {attempt} (validation): {validation_error}")
                    if attempt >= total_attempts:
                        break
                    current_code = self._request_patch(
                        user_prompt=user_prompt,
                        broken_code=current_code,
                        error_text=validation_error,
                        extra_fix_rules=extra_fix_rules,
                        log_callback=log_callback,
                    )
                    continue

            # Persist attempt source snapshot for debugging/transparency
            if write_code is not None:
                write_code(code_path, current_code)
            else:
                code_path.parent.mkdir(parents=True, exist_ok=True)
                code_path.write_text(current_code, encoding="utf-8")

            snapshot_path = code_path.with_name(f"{code_path.stem}_attempt{attempt}{code_path.suffix}")
            try:
                snapshot_path.write_text(current_code, encoding="utf-8")
            except Exception:
                pass

            # Remove stale output before running
            if output_path.exists():
                output_path.unlink(missing_ok=True)

            cmd = list(build_command(code_path, output_path))
            log(f"[self-heal:{self.engine_name}] Running: {' '.join(cmd)}")
            res: SubprocessResult = run_isolated_subprocess(
                cmd=cmd,
                cwd=cwd,
                env=env,
                timeout=timeout,
                log_callback=log_callback,
            )

            output_ok = output_path.is_file() and output_path.stat().st_size > 1024
            if res.ok and output_ok:
                log(
                    f"[self-heal:{self.engine_name}] Success on attempt {attempt} "
                    f"({res.duration_s:.1f}s, {output_path.stat().st_size / 1024:.1f} KB)"
                )
                return HealResult(
                    success=True,
                    output_path=output_path,
                    code_path=code_path,
                    attempts=attempt,
                    final_code=current_code,
                    error_history=error_history,
                )

            if res.ok and not output_ok:
                err_msg = (
                    f"Subprocess exited 0 but expected output file was missing or empty: {output_path}\n"
                    f"stdout/stderr tail:\n{res.error_tail(2500)}"
                )
            else:
                err_msg = (
                    f"Exit code {res.returncode} (timeout={res.timed_out}) after {res.duration_s:.1f}s:\n"
                    f"{res.error_tail(3800)}"
                )

            log(f"[self-heal:{self.engine_name}] Failure captured ({len(err_msg)} chars).")
            error_history.append(f"Attempt {attempt}: {err_msg}")

            if attempt >= total_attempts:
                break

            log(f"[self-heal:{self.engine_name}] Sending traceback to LLM for patch {attempt}/{self.max_retries}...")
            current_code = self._request_patch(
                user_prompt=user_prompt,
                broken_code=current_code,
                error_text=err_msg,
                extra_fix_rules=extra_fix_rules,
                log_callback=log_callback,
            )

        return HealResult(
            success=False,
            output_path=None,
            code_path=code_path,
            attempts=total_attempts,
            final_code=current_code,
            error_history=error_history,
        )

    def _request_patch(
        self,
        user_prompt: str,
        broken_code: str,
        error_text: str,
        extra_fix_rules: str,
        log_callback: Optional[LogFn] = None,
    ) -> str:
        fix_prompt = (
            f"The {self.engine_name} code below failed during headless execution.\n\n"
            f"### ORIGINAL USER REQUEST\n{user_prompt}\n\n"
            f"### FAILING CODE ({self.language})\n```{self.language}\n{broken_code}\n```\n\n"
            f"### ERROR / TRACEBACK\n```\n{error_text}\n```\n\n"
            f"### FIX RULES\n"
            f"- Return ONLY the complete, corrected {self.language} file inside a single fenced code block.\n"
            f"- Fix the root cause cleanly without removing the core animation intent.\n"
            f"- Preserve all required exports/class names/safe-zone constraints.\n"
            f"{extra_fix_rules}\n"
        )
        return self.llm.generate_code(
            prompt=fix_prompt,
            system_prompt=self.system_prompt,
            lang=self.language,
            temperature=0.15,
            log_callback=log_callback,
        )
