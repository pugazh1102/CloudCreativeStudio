import React from 'react';
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

export interface GeneratedCompProps {
  title?: string;
  subtitle?: string;
  accentColor?: string;
  transparent?: boolean;
  svgMarkup?: string;
  width?: number;
  height?: number;
  fps?: number;
  durationInFrames?: number;
  safeTopPct?: number;
  safeBottomPct?: number;
  safeLeftPct?: number;
  safeRightPct?: number;
}

export const GeneratedComp: React.FC<GeneratedCompProps> = ({
  title = 'Cloud Creative Studio',
  subtitle = 'வணக்கம் • Automated Motion Graphics',
  accentColor = '#38BDF8',
  transparent = false,
  svgMarkup = '',
  safeTopPct = 0.14,
  safeBottomPct = 0.25,
  safeLeftPct = 0.06,
  safeRightPct = 0.12,
}) => {
  const frame = useCurrentFrame();
  const {fps, durationInFrames, width, height} = useVideoConfig();

  const enter = spring({
    frame,
    fps,
    config: {damping: 14, stiffness: 120, mass: 0.9},
  });

  const subtitleOpacity = interpolate(frame, [14, 34], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - 18), durationInFrames],
    [1, 0],
    {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}
  );

  const pulse = 1 + Math.sin(frame / 10) * 0.03;

  const baseSize = Math.min(width, height);
  const titleSize = Math.round(baseSize * 0.072);
  const subtitleSize = Math.round(baseSize * 0.034);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: transparent ? 'transparent' : '#090D18',
        backgroundImage: transparent
          ? 'none'
          : `radial-gradient(circle at 25% 20%, ${accentColor}33 0%, transparent 48%), radial-gradient(circle at 80% 75%, #8B5CF633 0%, transparent 50%)`,
        fontFamily: "'Noto Sans Tamil', 'Poppins', 'Montserrat', sans-serif",
        opacity: exitOpacity,
      }}
    >
      <div
        style={{
          position: 'absolute',
          top: `${safeTopPct * 100}%`,
          bottom: `${safeBottomPct * 100}%`,
          left: `${safeLeftPct * 100}%`,
          right: `${safeRightPct * 100}%`,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          textAlign: 'center',
          gap: Math.round(baseSize * 0.03),
        }}
      >
        {svgMarkup ? (
          <div
            style={{
              width: Math.round(baseSize * 0.34),
              height: Math.round(baseSize * 0.34),
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              transform: `scale(${enter * pulse})`,
            }}
            dangerouslySetInnerHTML={{__html: svgMarkup}}
          />
        ) : (
          <svg
            width={Math.round(baseSize * 0.22)}
            height={Math.round(baseSize * 0.22)}
            viewBox="0 0 120 120"
            style={{transform: `scale(${enter}) rotate(${frame * 1.1}deg)`}}
          >
            <circle
              cx="60"
              cy="60"
              r="46"
              fill="none"
              stroke={accentColor}
              strokeWidth="6"
              strokeDasharray="190 95"
              strokeLinecap="round"
            />
            <polygon
              points="60,24 90,78 30,78"
              fill={`${accentColor}22`}
              stroke="#FFFFFF"
              strokeWidth="4"
              strokeLinejoin="round"
            />
          </svg>
        )}

        <div
          style={{
            fontSize: titleSize,
            fontWeight: 800,
            color: '#FFFFFF',
            lineHeight: 1.2,
            letterSpacing: '-0.02em',
            transform: `translateY(${(1 - enter) * 40}px)`,
            textShadow: transparent ? '0 4px 18px rgba(0,0,0,0.65)' : 'none',
          }}
        >
          {title}
        </div>

        <div
          style={{
            fontSize: subtitleSize,
            fontWeight: 500,
            color: '#CBD5E1',
            opacity: subtitleOpacity,
            lineHeight: 1.4,
            maxWidth: '90%',
          }}
        >
          {subtitle}
        </div>
      </div>
    </AbsoluteFill>
  );
};
