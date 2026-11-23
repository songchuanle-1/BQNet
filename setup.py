from setuptools import find_packages, setup

if __name__ == '__main__':
    setup(
        name='evoq3d',
        version='1.0',
        description='EvoQ3D: Evolving Feature-and-Anchor Query States for 3D Referring Expression Segmentation',
        packages=find_packages(include=['evoq3d', 'evoq3d.*', 'bqnet', 'bqnet.*']),
    )
