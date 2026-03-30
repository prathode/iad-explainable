#!/usr/bin/env python
"""
Comprehensive test runner for the anomaly detection project.

Runs all test suites:
- Configuration tests (test_config.py)
- Video module tests (test_video_simple.py)
- VLM backend tests (test_vlm.py)
- Integration tests (if available)

Generates a unified report.
"""

import sys
import subprocess
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class TestResult:
    """Result of a single test suite."""
    name: str
    success: bool
    output: str
    duration: float
    
    def __str__(self) -> str:
        status = "PASS" if self.success else "FAIL"
        return f"[{status}] {self.name} ({self.duration:.2f}s)"


class TestRunner:
    """Run all test suites and generate report."""
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.results: List[TestResult] = []
    
    def run_test_file(self, test_file: str, name: str) -> TestResult:
        """
        Run a single test file.
        
        Args:
            test_file: Path to test file
            name: Display name for test
            
        Returns:
            TestResult
        """
        print(f"\n{'='*60}")
        print(f"Running: {name}")
        print('='*60)
        
        start_time = time.time()
        
        try:
            result = subprocess.run(
                [sys.executable, test_file],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            duration = time.time() - start_time
            
            # Print output
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)
            
            success = result.returncode == 0
            
            return TestResult(
                name=name,
                success=success,
                output=result.stdout + result.stderr,
                duration=duration
            )
            
        except subprocess.TimeoutExpired:
            duration = time.time() - start_time
            return TestResult(
                name=name,
                success=False,
                output="Test timed out after 5 minutes",
                duration=duration
            )
        except Exception as e:
            duration = time.time() - start_time
            return TestResult(
                name=name,
                success=False,
                output=f"Error running test: {str(e)}",
                duration=duration
            )
    
    def run_all_tests(self) -> List[TestResult]:
        """Run all test suites."""
        tests = [
            ("test_config.py", "Configuration System"),
            ("test_video_simple.py", "Video Processing"),
            ("test_vlm.py", "VLM Backends"),
        ]
        
        for test_file, name in tests:
            test_path = self.project_root / test_file
            if test_path.exists():
                result = self.run_test_file(test_file, name)
                self.results.append(result)
            else:
                print(f"[SKIP] Test file not found: {test_file}")
        
        return self.results
    
    def print_summary(self):
        """Print summary of all test results."""
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        
        total_duration = 0
        passed = 0
        failed = 0
        
        for result in self.results:
            print(result)
            total_duration += result.duration
            if result.success:
                passed += 1
            else:
                failed += 1
        
        print("-"*80)
        print(f"Total: {len(self.results)} test suites")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")
        print(f"Total duration: {total_duration:.2f}s")
        print("="*80)
        
        return failed == 0
    
    def save_report(self, output_path: Path):
        """Save detailed test report to file."""
        with open(output_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("TEST REPORT\n")
            f.write("="*80 + "\n\n")
            
            for result in self.results:
                status = "PASS" if result.success else "FAIL"
                f.write(f"{result.name} [{status}]\n")
                f.write(f"Duration: {result.duration:.2f}s\n")
                f.write("-"*80 + "\n")
                f.write(result.output)
                f.write("\n" + "="*80 + "\n\n")
        
        print(f"\nDetailed report saved to: {output_path}")


def main():
    """Main entry point."""
    project_root = Path(__file__).parent
    
    print("\n" + "="*80)
    print("ANOMALY DETECTION PROJECT - TEST SUITE")
    print("="*80)
    
    runner = TestRunner(project_root)
    runner.run_all_tests()
    success = runner.print_summary()
    
    # Save report
    report_dir = project_root / "test_reports"
    report_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"test_report_{timestamp}.txt"
    runner.save_report(report_path)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
