import React from 'react';
import {Composition, CalculateMetadataFunction} from 'remotion';
import {GeneratedComp, GeneratedCompProps} from './GeneratedComp';

const defaultProps: GeneratedCompProps = {
  title: 'Cloud Creative Studio',
  subtitle: 'Automated Vector Motion & Tamil Typography',
  accentColor: '#38BDF8',
  transparent: false,
  svgMarkup: '',
  width: 1080,
  height: 1920,
  fps: 30,
  durationInFrames: 180,
  safeTopPct: 0.14,
  safeBottomPct: 0.25,
  safeLeftPct: 0.06,
  safeRightPct: 0.12,
};

const calculateMetadata: CalculateMetadataFunction<GeneratedCompProps> = async ({
  props,
}) => {
  return {
    width: Math.max(256, Number(props.width) || 1080),
    height: Math.max(256, Number(props.height) || 1920),
    fps: Math.max(15, Number(props.fps) || 30),
    durationInFrames: Math.max(30, Number(props.durationInFrames) || 180),
  };
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="GeneratedComp"
      component={GeneratedComp}
      durationInFrames={180}
      fps={30}
      width={1080}
      height={1920}
      defaultProps={defaultProps}
      calculateMetadata={calculateMetadata}
    />
  );
};
