import { Link } from 'expo-router';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

const views = [
  { lift: 'Squat', tip: 'Film from the side at hip height. Keep your hips, knees, ankles, and feet visible.' },
  { lift: 'Lunge', tip: 'Film from the side at hip height. Leave space for the full stride and keep both feet visible.' },
  { lift: 'Shoulder press', tip: 'Film straight on at chest height. Leave room above your head for both wrists at full extension.' },
];

export default function GuideScreen() {
  return (
    <SafeAreaView edges={['top', 'left', 'right']} style={styles.screen}>
      <ScrollView contentContainerStyle={styles.scroll}>
        <View style={styles.content}>
          <Text accessibilityRole="header" style={styles.title}>Filming guide</Text>
          <Text style={styles.body}>Keep your phone still and the joints you want to measure in frame. Start in the starting position and finish your last rep before cutting the clip.</Text>
          {views.map((view) => (
            <View key={view.lift} style={styles.card}>
              <Text style={styles.heading}>{view.lift}</Text>
              <Text style={styles.body}>{view.tip}</Text>
            </View>
          ))}
          <Text style={styles.body}>If a joint is hidden during the lift, some measurements may be unavailable.</Text>
          <Link href="/analyze" asChild>
            <Pressable accessibilityRole="button" style={styles.button}>
              <Text style={styles.buttonText}>Analyze a lift</Text>
            </Pressable>
          </Link>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#121614' },
  scroll: { paddingHorizontal: 20, paddingVertical: 24 },
  content: { width: '100%', maxWidth: 620, alignSelf: 'center', gap: 14 },
  title: { color: '#f4f6ef', fontSize: 36, fontWeight: '800', letterSpacing: -1.3 },
  heading: { color: '#f4f6ef', fontSize: 17, fontWeight: '700' },
  body: { color: '#b8c2b9', fontSize: 15, lineHeight: 22 },
  card: { backgroundColor: '#1c221e', borderRadius: 15, padding: 15, gap: 5 },
  button: { backgroundColor: '#ddf78a', borderRadius: 12, padding: 14, alignItems: 'center' },
  buttonText: { color: '#151a12', fontWeight: '800', fontSize: 15 },
});
