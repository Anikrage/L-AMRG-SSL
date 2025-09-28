#!/usr/bin/env python3
"""
L-AMRG-SSL Installation Verification Script
Comprehensive script to verify and install all dependencies for the L-AMRG-SSL framework.
"""

import os
import sys
import subprocess
import importlib
import platform
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings

# Suppress warnings during checks
warnings.filterwarnings('ignore')

class Colors:
    """ANSI color codes for terminal output."""
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    END = '\033[0m'

class InstallationVerifier:
    """Comprehensive installation verification and setup for L-AMRG-SSL."""
    
    def __init__(self):
        self.logger = self._setup_logging()
        self.requirements = self._get_requirements()
        self.system_info = self._get_system_info()
        self.verification_results = {}
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('installation_verification.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def _get_system_info(self) -> Dict[str, Any]:
        """Get comprehensive system information."""
        info = {
            'platform': platform.system(),
            'platform_version': platform.version(),
            'architecture': platform.architecture(),
            'python_version': sys.version,
            'python_executable': sys.executable,
            'pip_version': None,
            'cuda_available': False,
            'cuda_version': None,
            'gpu_info': []
        }
        
        # Get pip version
        try:
            result = subprocess.run([sys.executable, '-m', 'pip', '--version'], 
                                  capture_output=True, text=True, check=True)
            info['pip_version'] = result.stdout.strip()
        except:
            info['pip_version'] = "Not available"
        
        return info
    
    def _get_requirements(self) -> Dict[str, Dict[str, Any]]:
        """Define all required packages with versions and verification methods."""
        return {
            # Core Deep Learning Framework
            'torch': {
                'version': '2.1.0',
                'import_name': 'torch',
                'critical': True,
                'cuda_check': True,
                'install_cmd': 'torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121'
            },
            'torchvision': {
                'version': '0.16.0',
                'import_name': 'torchvision',
                'critical': True,
                'cuda_check': False,
                'install_cmd': None  # Installed with torch
            },
            
            # Graph Neural Networks
            'torch_geometric': {
                'version': '2.4.0',
                'import_name': 'torch_geometric',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'torch-geometric==2.4.0'
            },
            'torch_scatter': {
                'version': '2.1.0',
                'import_name': 'torch_scatter',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'torch-scatter -f https://pytorch-geometric.com/whl/torch-2.1.0+cu121.html'
            },
            'torch_sparse': {
                'version': '0.6.17',
                'import_name': 'torch_sparse',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'torch-sparse -f https://pytorch-geometric.com/whl/torch-2.1.0+cu121.html'
            },
            'torch_cluster': {
                'version': '1.6.1',
                'import_name': 'torch_cluster',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'torch-cluster -f https://pytorch-geometric.com/whl/torch-2.1.0+cu121.html'
            },
            
            # Medical Imaging Framework
            'monai': {
                'version': '1.3.0',
                'import_name': 'monai',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'monai[all]==1.3.0'
            },
            'SimpleITK': {
                'version': '2.3.1',
                'import_name': 'SimpleITK',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'SimpleITK==2.3.1'
            },
            'nibabel': {
                'version': '5.1.0',
                'import_name': 'nibabel',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'nibabel==5.1.0'
            },
            
            # Scientific Computing
            'numpy': {
                'version': '1.24.3',
                'import_name': 'numpy',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'numpy==1.24.3'
            },
            'scipy': {
                'version': '1.11.3',
                'import_name': 'scipy',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'scipy==1.11.3'
            },
            'sklearn': {
                'version': '1.3.0',
                'import_name': 'sklearn',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'scikit-learn==1.3.0'
            },
            'skimage': {
                'version': '0.21.0',
                'import_name': 'skimage',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'scikit-image==0.21.0'
            },
            'pandas': {
                'version': '2.0.3',
                'import_name': 'pandas',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'pandas==2.0.3'
            },
            
            # Visualization
            'matplotlib': {
                'version': '3.7.2',
                'import_name': 'matplotlib',
                'critical': False,
                'cuda_check': False,
                'install_cmd': 'matplotlib==3.7.2'
            },
            'seaborn': {
                'version': '0.12.2',
                'import_name': 'seaborn',
                'critical': False,
                'cuda_check': False,
                'install_cmd': 'seaborn==0.12.2'
            },
            
            # Experiment Tracking
            'wandb': {
                'version': '0.15.11',
                'import_name': 'wandb',
                'critical': False,
                'cuda_check': False,
                'install_cmd': 'wandb==0.15.11'
            },
            
            # BraTS Dataset Access
            'synapseclient': {
                'version': '3.2.0',
                'import_name': 'synapseclient',
                'critical': True,
                'cuda_check': False,
                'install_cmd': 'synapseclient>=3.2.0'
            },
            
            # Utilities
            'tqdm': {
                'version': '4.66.1',
                'import_name': 'tqdm',
                'critical': False,
                'cuda_check': False,
                'install_cmd': 'tqdm==4.66.1'
            },
            'psutil': {
                'version': '5.9.0',
                'import_name': 'psutil',
                'critical': False,
                'cuda_check': False,
                'install_cmd': 'psutil>=5.9.0'
            }
        }
    
    def print_header(self, title: str):
        """Print a formatted header."""
        print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{title.center(60)}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}\n")
    
    def print_status(self, message: str, status: str, color: str = Colors.GREEN):
        """Print a status message with color."""
        status_colors = {
            'PASS': Colors.GREEN,
            'FAIL': Colors.RED,
            'WARN': Colors.YELLOW,
            'INFO': Colors.BLUE
        }
        color = status_colors.get(status, color)
        print(f"{message:<50} [{color}{status}{Colors.END}]")
    
    def check_python_version(self) -> bool:
        """Check if Python version is compatible."""
        self.print_header("Python Version Check")
        
        version_info = sys.version_info
        required_major, required_minor = 3, 8
        
        current_version = f"{version_info.major}.{version_info.minor}.{version_info.micro}"
        required_version = f"{required_major}.{required_minor}+"
        
        if version_info.major >= required_major and version_info.minor >= required_minor:
            self.print_status(f"Python {current_version}", "PASS")
            self.print_status(f"Required: Python {required_version}", "INFO", Colors.BLUE)
            return True
        else:
            self.print_status(f"Python {current_version}", "FAIL")
            self.print_status(f"Required: Python {required_version}", "FAIL")
            print(f"\n{Colors.RED}ERROR: Python {required_version} or higher is required!{Colors.END}")
            return False
    
    def check_cuda_availability(self) -> Dict[str, Any]:
        """Check CUDA availability and version."""
        self.print_header("CUDA Availability Check")
        
        cuda_info = {
            'available': False,
            'version': None,
            'device_count': 0,
            'devices': []
        }
        
        try:
            import torch
            cuda_info['available'] = torch.cuda.is_available()
            
            if cuda_info['available']:
                cuda_info['version'] = torch.version.cuda
                cuda_info['device_count'] = torch.cuda.device_count()
                
                for i in range(cuda_info['device_count']):
                    props = torch.cuda.get_device_properties(i)
                    cuda_info['devices'].append({
                        'name': props.name,
                        'memory': props.total_memory,
                        'compute_capability': f"{props.major}.{props.minor}"
                    })
                
                self.print_status("CUDA Available", "PASS")
                self.print_status(f"CUDA Version: {cuda_info['version']}", "INFO", Colors.BLUE)
                self.print_status(f"GPU Count: {cuda_info['device_count']}", "INFO", Colors.BLUE)
                
                for i, device in enumerate(cuda_info['devices']):
                    memory_gb = device['memory'] / (1024**3)
                    self.print_status(f"GPU {i}: {device['name']}", "INFO", Colors.BLUE)
                    self.print_status(f"  Memory: {memory_gb:.1f}GB", "INFO", Colors.BLUE)
                    self.print_status(f"  Compute: {device['compute_capability']}", "INFO", Colors.BLUE)
                    
                    # Check if memory is sufficient for L-AMRG-SSL (<2GB target)
                    if memory_gb >= 2.0:
                        self.print_status(f"  Memory sufficient for L-AMRG-SSL", "PASS")
                    else:
                        self.print_status(f"  Memory may be limited", "WARN")
            else:
                self.print_status("CUDA Available", "FAIL")
                print(f"{Colors.YELLOW}WARNING: CUDA not available. Will use CPU-only versions.{Colors.END}")
                
        except ImportError:
            self.print_status("PyTorch not installed", "FAIL")
            
        return cuda_info
    
    def check_package_installation(self, package_name: str, package_info: Dict) -> bool:
        """Check if a specific package is properly installed."""
        try:
            # Try importing the package
            module = importlib.import_module(package_info['import_name'])
            
            # Get version if available
            version = None
            if hasattr(module, '__version__'):
                version = module.__version__
            elif package_name == 'torch':
                version = module.__version__
            elif package_name == 'sklearn':
                import sklearn
                version = sklearn.__version__
            
            status = "PASS"
            if version:
                self.print_status(f"{package_name} v{version}", status)
                
                # Check if version matches requirement (simplified check)
                required_version = package_info.get('version', '')
                if required_version and version != required_version:
                    status = "WARN"
                    self.print_status(f"  Required: v{required_version}", "WARN")
            else:
                self.print_status(f"{package_name} (version unknown)", status)
            
            # Special CUDA checks
            if package_info.get('cuda_check', False) and package_name == 'torch':
                if hasattr(module, 'cuda') and module.cuda.is_available():
                    self.print_status(f"  CUDA support", "PASS")
                else:
                    self.print_status(f"  CUDA support", "WARN")
            
            return True
            
        except ImportError as e:
            self.print_status(f"{package_name}", "FAIL")
            self.logger.warning(f"Failed to import {package_name}: {e}")
            return False
        except Exception as e:
            self.print_status(f"{package_name} (error)", "FAIL")
            self.logger.error(f"Error checking {package_name}: {e}")
            return False
    
    def install_package(self, package_name: str, package_info: Dict) -> bool:
        """Install a package using pip."""
        install_cmd = package_info.get('install_cmd')
        if not install_cmd:
            self.logger.warning(f"No install command for {package_name}")
            return False
        
        try:
            print(f"\n{Colors.YELLOW}Installing {package_name}...{Colors.END}")
            
            # Prepare pip command
            pip_cmd = [sys.executable, '-m', 'pip', 'install'] + install_cmd.split()
            
            # Run installation
            result = subprocess.run(pip_cmd, capture_output=True, text=True, check=True)
            
            self.print_status(f"Installing {package_name}", "PASS")
            return True
            
        except subprocess.CalledProcessError as e:
            self.print_status(f"Installing {package_name}", "FAIL")
            self.logger.error(f"Failed to install {package_name}: {e}")
            self.logger.error(f"Error output: {e.stderr}")
            return False
        except Exception as e:
            self.print_status(f"Installing {package_name}", "FAIL")
            self.logger.error(f"Unexpected error installing {package_name}: {e}")
            return False
    
    def check_project_structure(self) -> bool:
        """Check if the L-AMRG-SSL project structure exists."""
        self.print_header("Project Structure Check")
        
        required_dirs = [
            "src/core",
            "src/models", 
            "src/utils",
            "src/config",
            "src/datasets",
            "data/raw",
            "data/processed",
            "experiments/scripts",
            "experiments/notebooks"
        ]
        
        required_files = [
            "src/core/__init__.py",
            "src/core/lamrgssl.py",
            "src/core/adaptive_multi_resolution.py",
            "src/core/graph_neural_network.py",
            "src/core/self_supervised_learning.py",
            "src/core/uncertainty_processor.py",
            "requirements.txt",
            "setup_environment.sh"
        ]
        
        all_exist = True
        
        # Check directories
        for dir_path in required_dirs:
            if Path(dir_path).exists():
                self.print_status(f"Directory: {dir_path}", "PASS")
            else:
                self.print_status(f"Directory: {dir_path}", "FAIL")
                all_exist = False
        
        # Check files
        for file_path in required_files:
            if Path(file_path).exists():
                self.print_status(f"File: {file_path}", "PASS")
            else:
                self.print_status(f"File: {file_path}", "FAIL")
                all_exist = False
        
        return all_exist
    
    def test_core_functionality(self) -> bool:
        """Test basic functionality of L-AMRG-SSL components."""
        self.print_header("Core Functionality Test")
        
        try:
            # Test PyTorch tensor operations
            import torch
            x = torch.randn(2, 4, 32, 32, 32)
            y = torch.sum(x)
            self.print_status("PyTorch tensor operations", "PASS")
            
            # Test CUDA if available
            if torch.cuda.is_available():
                x_cuda = x.cuda()
                y_cuda = torch.sum(x_cuda)
                self.print_status("CUDA tensor operations", "PASS")
            else:
                self.print_status("CUDA tensor operations", "WARN")
            
            # Test torch_geometric
            from torch_geometric.data import Data
            edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long).t()
            data = Data(x=torch.randn(2, 3), edge_index=edge_index)
            self.print_status("PyTorch Geometric", "PASS")
            
            # Test MONAI
            from monai.transforms import Compose, ToTensor
            transform = Compose([ToTensor()])
            self.print_status("MONAI transforms", "PASS")
            
            # Test project imports (if structure exists)
            if Path("src/core/lamrgssl.py").exists():
                sys.path.insert(0, str(Path.cwd()))
                try:
                    from src.core.lamrgssl import LAMRGSSL
                    model = LAMRGSSL(input_channels=4, num_classes=4)
                    self.print_status("L-AMRG-SSL import", "PASS")
                except Exception as e:
                    self.print_status("L-AMRG-SSL import", "FAIL")
                    self.logger.error(f"L-AMRG-SSL import error: {e}")
            
            return True
            
        except Exception as e:
            self.print_status("Core functionality test", "FAIL")
            self.logger.error(f"Core functionality test failed: {e}")
            return False
    
    def check_synapse_client(self) -> bool:
        """Check Synapse client for BraTS 2024 data access."""
        self.print_header("Synapse Client Check")
        
        try:
            import synapseclient
            syn = synapseclient.Synapse()
            
            self.print_status("Synapse client import", "PASS")
            
            # Check if logged in (will show current status)
            try:
                profile = syn.getUserProfile()
                if profile.get('userName'):
                    self.print_status(f"Synapse login: {profile['userName']}", "PASS")
                else:
                    self.print_status("Synapse login", "WARN")
                    print(f"{Colors.YELLOW}  Run 'synapse login' to authenticate{Colors.END}")
            except:
                self.print_status("Synapse login", "WARN")
                print(f"{Colors.YELLOW}  Run 'synapse login' to authenticate{Colors.END}")
            
            # Show BraTS 2024 dataset info
            self.print_status("BraTS 2024 ID: syn64952546", "INFO", Colors.BLUE)
            print(f"{Colors.BLUE}  Download with: synapse get -r syn64952546{Colors.END}")
            
            return True
            
        except ImportError:
            self.print_status("Synapse client import", "FAIL")
            return False
        except Exception as e:
            self.print_status("Synapse client check", "FAIL")
            self.logger.error(f"Synapse client error: {e}")
            return False
    
    def run_comprehensive_check(self, auto_install: bool = False) -> Dict[str, Any]:
        """Run comprehensive installation verification."""
        
        print(f"{Colors.BOLD}{Colors.MAGENTA}")
        print("🧠 L-AMRG-SSL Installation Verification")
        print("   Lightweight Adaptive Multi-Resolution Graph-Enhanced SSL")
        print(f"{Colors.END}")
        
        results = {
            'python_ok': False,
            'cuda_info': {},
            'packages': {},
            'project_structure': False,
            'functionality': False,
            'synapse': False,
            'overall_status': 'FAIL'
        }
        
        # 1. Check Python version
        results['python_ok'] = self.check_python_version()
        if not results['python_ok']:
            print(f"\n{Colors.RED}CRITICAL: Python version incompatible. Stopping verification.{Colors.END}")
            return results
        
        # 2. Check CUDA
        results['cuda_info'] = self.check_cuda_availability()
        
        # 3. Check packages
        self.print_header("Package Installation Check")
        
        failed_packages = []
        critical_failed = []
        
        for package_name, package_info in self.requirements.items():
            success = self.check_package_installation(package_name, package_info)
            results['packages'][package_name] = success
            
            if not success:
                failed_packages.append(package_name)
                if package_info.get('critical', False):
                    critical_failed.append(package_name)
        
        # 4. Auto-install failed packages if requested
        if auto_install and failed_packages:
            self.print_header("Auto-Installation")
            for package_name in failed_packages:
                package_info = self.requirements[package_name]
                if package_info.get('install_cmd'):
                    success = self.install_package(package_name, package_info)
                    if success:
                        # Re-check after installation
                        results['packages'][package_name] = self.check_package_installation(package_name, package_info)
        
        # 5. Check project structure
        results['project_structure'] = self.check_project_structure()
        
        # 6. Test core functionality
        if not critical_failed:
            results['functionality'] = self.test_core_functionality()
        
        # 7. Check Synapse client
        results['synapse'] = self.check_synapse_client()
        
        # 8. Overall status
        if (results['python_ok'] and 
            not critical_failed and 
            results['functionality'] and
            results['synapse']):
            results['overall_status'] = 'PASS'
        elif not critical_failed:
            results['overall_status'] = 'PARTIAL'
        else:
            results['overall_status'] = 'FAIL'
        
        # Summary
        self.print_summary(results, failed_packages, critical_failed)
        
        return results
    
    def print_summary(self, results: Dict, failed_packages: List[str], critical_failed: List[str]):
        """Print verification summary."""
        self.print_header("Verification Summary")
        
        # Overall status
        status_colors = {
            'PASS': Colors.GREEN,
            'PARTIAL': Colors.YELLOW,
            'FAIL': Colors.RED
        }
        
        status = results['overall_status']
        color = status_colors[status]
        
        print(f"{Colors.BOLD}Overall Status: {color}{status}{Colors.END}\n")
        
        # Detailed results
        cuda_available = results['cuda_info'].get('available', False)
        gpu_count = results['cuda_info'].get('device_count', 0)
        
        self.print_status("Python Version", "PASS" if results['python_ok'] else "FAIL")
        self.print_status("CUDA Support", "PASS" if cuda_available else "WARN")
        if cuda_available:
            self.print_status(f"GPU Count: {gpu_count}", "INFO", Colors.BLUE)
        
        passed_packages = sum(1 for v in results['packages'].values() if v)
        total_packages = len(results['packages'])
        self.print_status(f"Packages: {passed_packages}/{total_packages}", 
                         "PASS" if passed_packages == total_packages else "PARTIAL")
        
        self.print_status("Project Structure", "PASS" if results['project_structure'] else "WARN")
        self.print_status("Core Functionality", "PASS" if results['functionality'] else "FAIL")
        self.print_status("Synapse Client", "PASS" if results['synapse'] else "WARN")
        
        # Recommendations
        print(f"\n{Colors.BOLD}Recommendations:{Colors.END}")
        
        if status == 'PASS':
            print(f"{Colors.GREEN}✓ System ready for L-AMRG-SSL development!{Colors.END}")
            print(f"{Colors.GREEN}✓ You can proceed with training on BraTS 2024 data{Colors.END}")
        
        elif status == 'PARTIAL':
            print(f"{Colors.YELLOW}⚠ System partially ready with some limitations{Colors.END}")
            if failed_packages:
                print(f"{Colors.YELLOW}⚠ Failed packages: {', '.join(failed_packages)}{Colors.END}")
        
        else:  # FAIL
            print(f"{Colors.RED}✗ System not ready - critical issues found{Colors.END}")
            if critical_failed:
                print(f"{Colors.RED}✗ Critical packages missing: {', '.join(critical_failed)}{Colors.END}")
        
        # Next steps
        print(f"\n{Colors.BOLD}Next Steps:{Colors.END}")
        
        if not results['synapse']:
            print(f"1. Run: {Colors.CYAN}synapse login{Colors.END}")
            print(f"2. Download BraTS 2024: {Colors.CYAN}synapse get -r syn64952546{Colors.END}")
        
        if not results['project_structure']:
            print(f"3. Ensure all project files are in place")
        
        if status in ['PASS', 'PARTIAL']:
            print(f"4. Start training: {Colors.CYAN}python experiments/scripts/train_lamrgssl.py{Colors.END}")
    
    def generate_report(self, results: Dict) -> str:
        """Generate a detailed verification report."""
        report = f"""
L-AMRG-SSL Installation Verification Report
==========================================
Generated: {pd.Timestamp.now()}

System Information:
- Platform: {self.system_info['platform']}
- Python: {sys.version.split()[0]}
- CUDA Available: {results['cuda_info'].get('available', False)}

Package Status:
"""
        
        for pkg, status in results['packages'].items():
            status_str = "✓ PASS" if status else "✗ FAIL"
            report += f"- {pkg}: {status_str}\n"
        
        report += f"""
Overall Status: {results['overall_status']}

Recommendations: See terminal output for detailed recommendations.
"""
        
        return report

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="L-AMRG-SSL Installation Verification")
    parser.add_argument('--auto-install', action='store_true', 
                       help='Automatically attempt to install missing packages')
    parser.add_argument('--report', action='store_true',
                       help='Generate detailed report file')
    parser.add_argument('--quiet', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    verifier = InstallationVerifier()
    
    try:
        results = verifier.run_comprehensive_check(auto_install=args.auto_install)
        
        if args.report:
            report = verifier.generate_report(results)
            with open('installation_report.txt', 'w') as f:
                f.write(report)
            print(f"\n{Colors.BLUE}Detailed report saved to: installation_report.txt{Colors.END}")
        
        # Exit code based on results
        if results['overall_status'] == 'PASS':
            sys.exit(0)
        elif results['overall_status'] == 'PARTIAL':
            sys.exit(1)
        else:
            sys.exit(2)
            
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Verification interrupted by user{Colors.END}")
        sys.exit(130)
    except Exception as e:
        print(f"\n{Colors.RED}Unexpected error during verification: {e}{Colors.END}")
        sys.exit(1)

if __name__ == "__main__":
    main()
